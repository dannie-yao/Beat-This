"""实验四的固定分组。索引从 0 开始，按三角滤波器中心频率划分。"""
import numpy as np

from src.dsp.features import mel_edges_hz

BANDS = ("low", "mid", "high")
CUTS_HZ = (200, 2000)


def band_indices(centers_hz):
    """分界点本身归入较高频段。"""
    return np.searchsorted(CUTS_HZ, centers_hz, side="right")


def channel_bands():
    """返回 128 个通道的频段编号，0、1、2 依次代表低、中、高频。"""
    return band_indices(mel_edges_hz()[1:-1])
