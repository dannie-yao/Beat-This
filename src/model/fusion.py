"""仅移动时间点，保持节拍顺序和首拍身份。"""
import numpy as np
from src.common.io import FPS

RADIUS = .040
ALPHA = .5


def correct(beats, downbeats, peaks, flux, alpha=ALPHA):
    beats, downbeats = np.asarray(beats, float), np.asarray(downbeats, float)
    if not 0 <= alpha <= 1 or (np.diff(beats) <= 0).any():
        raise ValueError("非法融合系数或节拍顺序")
    if not np.isin(downbeats, beats).all():
        raise ValueError("首拍须属于节拍")
    times = peaks / FPS
    moved = beats.copy()
    if len(times):
        right = np.searchsorted(times, beats)
        i = np.clip(right-1, 0, len(times)-1)
        j = np.minimum(right, len(times)-1)
        a, b = np.abs(times[i]-beats), np.abs(times[j]-beats)
        tie = np.abs(a-b) < 1e-12
        prefer_right = np.where(tie, flux[peaks[j]] > flux[peaks[i]], b < a)
        delta = times[np.where(prefer_right, j, i)] - beats
        mask = np.abs(delta) <= RADIUS + 1e-12
        moved[mask] = np.round(beats[mask] + alpha*delta[mask], 12)
        # 冲突对两端均保留原时间，直至严格递增。
        while (np.diff(moved) <= 0).any():
            collisions = np.flatnonzero(np.diff(moved) <= 0)
            idx = np.r_[collisions, collisions+1]
            moved[idx] = beats[idx]
    return moved, moved[np.searchsorted(beats, downbeats)]
