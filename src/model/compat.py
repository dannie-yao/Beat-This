"""Beat This 官方数据集的 Windows 路径兼容处理。"""

import os
from pathlib import Path

import numpy as np
from beat_this.dataset.dataset import BeatTrackingDataset


def _get_spect_windows(self, item):
    """兼容 Windows 路径分隔符的频谱读取方法。"""

    spect_path = Path(item["spect_path"])

    try:
        dataset, filename = spect_path.as_posix().split("/", 1)
        spect = self.spects[dataset][filename[:-4]]
    except KeyError:
        spect = np.load(
            self.spect_basepath / spect_path,
            mmap_mode="r"
        )

    return spect


def apply_windows_compat():
    """在 Windows 环境下启用路径兼容处理。"""

    if os.name == "nt":
        BeatTrackingDataset._get_spect = _get_spect_windows