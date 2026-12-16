"""实验四 G0～G6。只改变 log-Mel 的频率通道，保留全部时间帧。"""
import numpy as np

from src.dsp.frequency_bands import channel_bands

# 三列依次对应低、中、高频，1 表示保留。
GROUPS = {
    "G0": (1, 1, 1),
    "G1": (1, 0, 0),
    "G2": (0, 1, 0),
    "G3": (0, 0, 1),
    "G4": (0, 1, 1),
    "G5": (1, 0, 1),
    "G6": (1, 1, 0),
}


def keep_channels(group):
    """返回长度为 128 的布尔数组，True 表示保留原通道。"""
    if group not in GROUPS:
        raise ValueError(f"未知频谱条件 {group!r}，应为 G0～G6")
    return np.asarray(GROUPS[group], dtype=bool)[channel_bands()]


def apply_mask(spectrogram, group):
    """返回独立的 T×128 数组，保持输入精度。静音对应 log1p(0) = 0。"""
    x = np.asarray(spectrogram)
    if x.ndim != 2 or x.shape[1] != 128 or not len(x):
        raise ValueError("频谱必须为非空的 T×128 数组")
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise ValueError("频谱应为有限浮点数")
    keep = keep_channels(group)
    out = x.copy()
    out[:, ~keep] = 0
    return out
