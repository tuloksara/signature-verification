import numpy as np
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass, field
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
import io
import re
import zipfile

from local_features import LocalFeatures

@dataclass
class Signature:
    user_id: str
    signature_id: str
    origin: str
    n: int

    x: np.ndarray
    y: np.ndarray
    pressure: np.ndarray
    time: np.ndarray
    pen_down: np.ndarray

    local_input: torch.Tensor = None 

    local_features: dict[str, np.ndarray] = field(default_factory=dict)


class SiameseDataset(Dataset):
    def __init__(self, pairs, pairs_per_epoch=None):
        self.pairs = pairs
        self.pairs_per_epoch = pairs_per_epoch if pairs_per_epoch is not None else len(pairs)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.pairs_per_epoch

    def __getitem__(self, idx):
        s1, s2, y = self.pairs[(self.epoch * self.pairs_per_epoch + idx) % len(self.pairs)]
        label = torch.tensor(float(y), dtype=torch.float32)
        return s1.local_input, s2.local_input, label
    

def _collate_group(items):
    return {
        "local_in": pad_sequence(items, batch_first=True),
        "valid_lengths": torch.tensor([s.size(0) for s in items]),
    }

def collate_batch(batch):
    local_1, local_2, labels = zip(*batch)
    return _collate_group(local_1), _collate_group(local_2), torch.stack(labels)


def load_db(zip_path=None):
    if zip_path is None:
        zip_path = Path(__file__).parent / "db" / "DeepSignDB.zip"

    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP not found: {zip_path.resolve()}")

    development = []
    evaluation = []

    with zipfile.ZipFile(zip_path) as z:
        for path in z.namelist():
            parts = Path(path).parts

            if len(parts) < 4:
                continue

            if parts[0].lower() != "deepsigndb":
                continue

            if parts[1] not in {"Development", "Evaluation"}:
                continue

            if parts[2].lower() != "stylus":
                continue

            if not path.lower().endswith(".txt"):
                continue

            split = parts[1]
            user_id, signature_id, genuine = _parse_filename(path)

            with z.open(path) as f:
                data = np.loadtxt(io.TextIOWrapper(f), skiprows=1)

            if data.ndim == 1:
                data = data.reshape(1, -1)

            n = data.shape[0]
            pen_down = None

            if data.shape[1] == 4:
                x, y, time, pressure = data.T
            elif data.shape[1] == 6:
                x, y, time, _, _, pressure = data.T
            elif data.shape[1] == 7:
                x, y, time, pen_down, _, _, pressure = data.T
            else:
                raise ValueError(f"Unexpected number of columns ({data.shape[1]}): {path}")

            time = time - time[0]
            time = np.maximum.accumulate(time)
            time = time + np.arange(len(time)) * 1e-6

            if pen_down is None:
                pen_down = np.where(pressure > 0, 1.0, 0.0)

            local_features = { 
                    LocalFeatures.X: x, 
                    LocalFeatures.Y: y, 
                    LocalFeatures.PRESSURE: pressure, 
                    LocalFeatures.TIME: time,
                    LocalFeatures.PEN_DOWN: pen_down
            }

            signature = Signature(user_id=user_id, signature_id=signature_id, origin=genuine, n=n, x=x, y=y, pressure=pressure, time=time, pen_down=pen_down, local_features=local_features)

            if split == "Development":
                development.append(signature)
            else:
                evaluation.append(signature)

    return development, evaluation


def load_pairs_from_file(file_name, signatures):
    pairs = []

    path = Path(__file__).parent / "db" / file_name
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split()
                
            id1, id2, label = parts
            label = 1.0 - float(label)        
            pairs.append((signatures[id1], signatures[id2], label))

    return pairs

def _parse_filename(filename):
    p = Path(filename)
    m = re.match(r"u(\d+)_(g|s)_(.+)$", p.stem, re.I)   
    if not m:
        raise ValueError(f"Unknown filename format: {filename}")
    return int(m.group(1)), p.name, m.group(2).lower()
