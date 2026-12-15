"""GTZAN 数据与实验一结果。时间单位秒，保留开头供可视化。"""
from pathlib import Path
import csv

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official/data"
SPECT = DATA / "audio/spectrograms/gtzan.npz"
PRED = ROOT / "results/predictions/exp01"
METRICS = ROOT / "results/metrics/exp01"
MODELS = tuple(f"{family}{i}" for family in ("final", "small") for i in range(3))
FPS = 50


def load_valid_tracks():
    with (METRICS / "valid_tracks.csv").open(encoding="utf-8-sig") as f:
        return [row["track_id"] for row in csv.DictReader(f)]


def load_spectrogram(track_id, *, archive=None):
    """返回可直接修改的 (T, 128) float32 数组。批处理可复用打开的 npz。"""
    if archive is None:
        with np.load(SPECT) as z:
            return load_spectrogram(track_id, archive=z)
    return archive[f"{track_id}/track"].astype(np.float32)


def load_annotation(track_id, *, frames=None):
    if frames is None:
        frames = len(load_spectrogram(track_id))
    path = DATA / "annotations/gtzan/annotations/beats" / f"{track_id}.beats"
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != 2:
        raise ValueError(f"{track_id} 缺少拍号")
    times, positions = a.T
    valid = (times >= 0) & (times < frames / FPS)
    return times[valid], times[valid & (positions == 1)]


def load_prediction(track_id, model_name, *, archive=None):
    if model_name not in MODELS:
        raise ValueError(model_name)
    if archive is None:
        with np.load(PRED / f"{model_name}.npz") as z:
            return load_prediction(track_id, model_name, archive=z)
    return archive[f"{track_id}/beats"], archive[f"{track_id}/downbeats"]
