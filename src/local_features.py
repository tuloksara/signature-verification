class LocalFeatures:
    X = "x"
    Y = "y"
    PRESSURE = "pressure"
    TIME = "time"
    PEN_DOWN = "pen_down"
    DT = "dt"

    VX = "vx"
    VY = "vy"
    VR = "vr"
    VAZ = "vaz"
    VAL = "val"
    VP = "vp"
    V = "v"
    THETA_V = "theta_v"
    SIN_THETA_V = "sin_theta_v"
    COS_THETA_V = "cos_theta_v"

    AX = "ax"
    AY = "ay"
    AR = "ar"
    AP = "ap"
    A = "a"
    AC = "ac"
    AT = "at"
    THETA_A = "theta_a"
    SIN_THETA_A = "sin_theta_a"
    COS_THETA_A = "cos_theta_a"
    BETA_A = "beta_a"
    SIN_BETA_A = "sin_beta_a"
    COS_BETA_A = "cos_beta_a"

    JX = "jx"
    JY = "jy"
    JR = "jr"
    JP = "jp"
    J = "j"
    JC = "jc"
    JT = "jt"
    THETA_J = "theta_j"
    SIN_THETA_J = "sin_theta_j"
    COS_THETA_J = "cos_theta_j"
    BETA_J = "beta_j"
    SIN_BETA_J = "sin_beta_j"
    COS_BETA_J = "cos_beta_j"

    DISTANCE = "distance"
    CURVATURE = "curvature"
    R = "r"
    LOG_K = "log_k"

    # 16 base local features
    BASE_LIST = [
        X, Y, PRESSURE, DT, VP, VX, VY, THETA_V, V, AX, AY, A, AT, AC, J, DISTANCE                   
    ]




