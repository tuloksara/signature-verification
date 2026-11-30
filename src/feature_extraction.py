import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from numpy.lib.stride_tricks import sliding_window_view
from numpy.polynomial.legendre import legvander
from numpy.polynomial.chebyshev import chebvander

from data import Signature
from local_features import LocalFeatures


def z_normalization(features: np.ndarray) -> np.ndarray:
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True) + 1e-8

    return (features - mean) / std


def extract_local_features(signature: Signature, feature_keys: list[str] = LocalFeatures.BASE_LIST, all: bool = False) -> np.ndarray:
    _calculate_local_features(signature, True, all)

    feature_list = [signature.local_features[k] for k in feature_keys if k in signature.local_features]  
    return np.column_stack(feature_list)  


def resample_features(features: np.ndarray, time_array: np.ndarray, target_length: int = 512):
    t_max = time_array[-1]

    actual_indexes = time_array / t_max
    target_indexes = np.linspace(0, 1, num=target_length)

    interpolator = interp1d(actual_indexes, features, axis=0, kind='linear')
    return interpolator(target_indexes)


def extract_aps(features, window_size=10):
    features = np.asarray(features, dtype=np.float64)
    steps, d = features.shape

    t = np.linspace(0, 1, num=steps).reshape(-1, 1)
    path = np.concatenate([t, features], axis=1)

    diffs = np.diff(path, axis=0)
    diff_windows = sliding_window_view(diffs, window_size - 1, axis=0).transpose(0, 2, 1)
    first = path[: len(diff_windows)][:, None, :]
    inc = np.concatenate([first, diff_windows], axis=1)

    sum = np.cumsum(inc, axis=1)
    prev = sum - inc
    level1 = sum[:, -1]
    level2 = np.einsum("nwi,nwj->nij", prev, inc) + 0.5 * np.einsum("nwi,nwj->nij", inc, inc)

    n = len(inc)
    return np.concatenate([np.ones((n, 1)), level1, level2.reshape(n, -1)], axis=1).astype(np.float64)


def extract_lnps(x, y, pressure, time, window_size: int = 11, max_length: int = 512):
    base_features = np.column_stack((x, y, pressure)).astype(np.float32)
    lnps = _length_normalized_path_signature(base_features, window_size=window_size)

    vx = np.gradient(x, time)
    vy = np.gradient(y, time)
    vp = np.gradient(pressure, time)
    ax = np.gradient(vx, time)
    ay = np.gradient(vy, time)
    kinematics = np.column_stack((vx, vy, vp, ax, ay))  

    kinematics = z_normalization(kinematics).astype(np.float32)

    return np.concatenate((lnps, kinematics), axis=1)  


def _length_normalized_path_signature(features: np.ndarray, window_size: int = 11, order: int = 2) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    _steps, d = features.shape

    increments = np.diff(features, axis=0)
    window_increments = sliding_window_view(increments, window_size - 1, axis=0).transpose(0, 2, 1)

    L_path = np.linalg.norm(window_increments, axis=2).sum(axis=1)     
    L_path = np.where(L_path < 1e-8, 1.0, L_path)

    levels_count = [d ** k for k in range(order + 1)]                   
    degrees = np.repeat(np.arange(order + 1), levels_count)              
    normalization = L_path[:, None] ** degrees[None, :]               

    sum = np.cumsum(window_increments, axis=1)
    prev = sum - window_increments
    level1 = sum[:, -1]
    level2 = np.einsum("nwi,nwj->nij", prev, window_increments) + 0.5 * np.einsum("nwi,nwj->nij", window_increments, window_increments)

    n = len(window_increments)
    signatures = np.concatenate([np.ones((n, 1)), level1, level2.reshape(n, -1)], axis=1)

    lnps = (signatures / normalization).astype(np.float32)
    return z_normalization(lnps)


def resample_features_arc_length(x: np.ndarray, y: np.ndarray, features: np.ndarray, target_length: int = 512):
    features = np.asarray(features, dtype=float)
    xy = np.column_stack([x, y])

    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s = s / s[-1] if s[-1] > 1e-9 else np.linspace(0, 1, len(s))

    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    s, features = s[keep], features[keep]

    target = np.linspace(0, 1, num=target_length)
    return interp1d(s, features, axis=0, kind='linear')(target)


def stft_features(x, y, t, n_fft=16):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    vx = np.gradient(x, t)
    vy = np.gradient(y, t)

    sig = torch.from_numpy(np.stack([x, y, vx, vy]).astype(np.float32))
    sig = sig - sig.mean(dim=1, keepdim=True)

    s = torch.stft(sig, n_fft, hop_length=1, window=torch.hann_window(n_fft), center=False, return_complex=True)
    s = torch.log1p(s.abs())

    return s.reshape(-1, s.shape[-1]).T


def polynomial_features(features: np.ndarray, window: int = 15, degree: int = 3, method: str = 'legendre'):
    vander = {'legendre': legvander, 'chebyshev': chebvander}[method]

    projection = np.linalg.pinv(vander(np.linspace(-1, 1, window), degree))
    coefficients = np.einsum('dw,tcw->tcd', projection, _sliding_windows(features, window))

    return coefficients.reshape(len(features), -1)


def log_covariance_features(features: np.ndarray, window: int = 15, delta: float = 1e-4):
    channels = features.shape[1]

    windows = _sliding_windows(features, window)
    windows = windows - windows.mean(axis=2, keepdims=True)

    covariance = windows @ windows.transpose(0, 2, 1) / (window - 1) + delta * np.eye(channels)

    values, vectors = np.linalg.eigh(covariance)
    log_covariance = (vectors * np.log(values)[:, None, :]) @ vectors.transpose(0, 2, 1)
    rows, cols = np.triu_indices(channels)

    return log_covariance[:, rows, cols] * np.where(rows == cols, 1, np.sqrt(2))



def _sliding_windows(features: np.ndarray, window: int):
    padded = np.pad(features, ((window // 2, (window - 1) // 2), (0, 0)), mode='edge')
    return sliding_window_view(padded, window, axis=0)


def _calculate_local_features(signature: Signature, use_filter: bool = True, all: bool = False) -> None:
    x = signature.x
    y = signature.y
    pressure = signature.pressure
    t = signature.time 

    dt = np.diff(t, prepend=t[0])

    if use_filter:
        x = savgol_filter(x, 11, 3)
        y = savgol_filter(y, 11, 3)
        pressure = savgol_filter(pressure, 11, 3)

    vx = np.gradient(x, t)
    vy = np.gradient(y, t)
    v = np.sqrt(vx**2 + vy**2)
    theta_v = np.arctan2(vy, vx)
    vp = np.gradient(pressure, t)
    
    sin_theta_v = np.sin(theta_v)
    cos_theta_v = np.cos(theta_v)

    distance = np.sqrt(x**2 + y**2)

    ax = np.gradient(vx, t)
    ay = np.gradient(vy, t)
    a = np.sqrt(ax**2 + ay**2)
    at = ax * cos_theta_v + ay * sin_theta_v
    ac = ax * (-sin_theta_v) + ay * cos_theta_v

    jx = np.gradient(ax, t)
    jy = np.gradient(ay, t)
    j = np.sqrt(jx**2 + jy**2)

    signature.local_features.update({
        LocalFeatures.X: x,
        LocalFeatures.Y: y,
        LocalFeatures.PRESSURE: pressure,
        LocalFeatures.VX: vx,
        LocalFeatures.VY: vy,
        LocalFeatures.VP: vp,
        LocalFeatures.V: v,
        LocalFeatures.THETA_V: theta_v,
        LocalFeatures.AX: ax,
        LocalFeatures.AY: ay,
        LocalFeatures.A: a,
        LocalFeatures.AC: ac,
        LocalFeatures.AT: at,
        LocalFeatures.J: j,
        LocalFeatures.DISTANCE: distance,
        LocalFeatures.DT: dt
    })

    if not all:
        return

    vr = np.gradient(distance, t)
    ar = np.gradient(vr, t)
    ap = np.gradient(vp, t)

    theta_a = np.arctan2(ay, ax)
    sin_theta_a = np.sin(theta_a)
    cos_theta_a = np.cos(theta_a)

    tx = cos_theta_v
    ty = sin_theta_v
    nx = -ty
    ny = tx

    beta_a = np.arctan2(ac, at)
    sin_beta_a = np.sin(beta_a)
    cos_beta_a = np.cos(beta_a)

    jr = np.gradient(ar, t)
    jp = np.gradient(ap, t)

    theta_j = np.arctan2(jy, jx)
    sin_theta_j = np.sin(theta_j)
    cos_theta_j = np.cos(theta_j)

    jt = jx * tx + jy * ty
    jc = jx * nx + jy * ny

    beta_j = np.arctan2(jc, jt)
    sin_beta_j = np.sin(beta_j)
    cos_beta_j = np.cos(beta_j)

    curvature = np.divide(np.abs(vx * ay - vy * ax), v**3, out=np.zeros_like(v, dtype=float), where=v != 0)
    radius = np.divide(1.0, curvature, out=np.zeros_like(curvature, dtype=float), where=curvature != 0)
    log_k = np.log(np.maximum(radius, 1e-12))

    signature.local_features.update({
        LocalFeatures.VR: vr,
        LocalFeatures.SIN_THETA_V: sin_theta_v,
        LocalFeatures.COS_THETA_V: cos_theta_v,
        LocalFeatures.AR: ar,
        LocalFeatures.AP: ap,
        LocalFeatures.THETA_A: theta_a,
        LocalFeatures.SIN_THETA_A: sin_theta_a,
        LocalFeatures.COS_THETA_A: cos_theta_a,
        LocalFeatures.BETA_A: beta_a,
        LocalFeatures.SIN_BETA_A: sin_beta_a,
        LocalFeatures.COS_BETA_A: cos_beta_a,
        LocalFeatures.JX: jx,
        LocalFeatures.JY: jy,
        LocalFeatures.JR: jr,
        LocalFeatures.JP: jp,
        LocalFeatures.JC: jc,
        LocalFeatures.JT: jt,
        LocalFeatures.THETA_J: theta_j,
        LocalFeatures.SIN_THETA_J: sin_theta_j,
        LocalFeatures.COS_THETA_J: cos_theta_j,
        LocalFeatures.BETA_J: beta_j,
        LocalFeatures.SIN_BETA_J: sin_beta_j,
        LocalFeatures.COS_BETA_J: cos_beta_j,
        LocalFeatures.CURVATURE: curvature,
        LocalFeatures.LOG_K: log_k,
        LocalFeatures.R: radius
    })