"""在预计算的 log-Mel 上提取正向频谱通量和局部显著峰。"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from src.common.io import FPS


def spectral_flux(mel):
    x = np.asarray(mel, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 128 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("需要有限非空 (T,128) log-Mel")
    return np.r_[0., np.maximum(np.diff(x, axis=0), 0).sum(axis=1)]


def onset_peaks(flux):
    # 当前帧减上一帧，差值记在当前帧。以约一秒的局部中位数为基线。
    baseline = median_filter(flux, size=FPS+1, mode="nearest")
    threshold = baseline + median_filter(abs(flux-baseline), size=FPS+1, mode="nearest")
    peaks, _ = find_peaks(flux)
    return peaks[flux[peaks] > threshold[peaks]], threshold
