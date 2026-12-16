"""阶段三：python -m experiments.exp04_frequency.run_ablation [--smoke]。

先对三首歌的全部权重、条件进行实测，再复用实验一 G0 预测。只保存逐曲原始结果。
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src.common.io import (ROOT, MODELS, METRICS, PRED, SPECT, load_annotation,
                           load_prediction, load_spectrogram, load_valid_tracks)
from src.dsp.evaluation import START, TOL, evaluate_events
from src.dsp.frequency_mask import GROUPS, apply_mask, keep_channels
from src.model.inference import BeatPredictor

OUT = METRICS.parent / "exp04"
EVENTS = ("beat", "downbeat")
SMOKE = ("gtzan_blues_00000", "gtzan_reggae_00051", "gtzan_reggae_00002")
MASKS = tuple(g for g in GROUPS if g != "G0")
BLOCK = 25


def save_archive(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def score(track, model, group, refs, predictions, baseline):
    row = dict(track_id=track, model=model, group=group)
    for kind, ref, pred in zip(EVENTS, refs, predictions, strict=True):
        stats = evaluate_events(ref, pred)
        row.update({f"{kind}_{key}": val for key, val in stats.items()})
        if group == "G0":
            expected = baseline.at[(track, model), f"{kind}_f1"]
            np.testing.assert_allclose(stats["f1"], expected, atol=1e-10, rtol=0)
    return row


def smoke(specs, baseline):
    rows = []
    for model in MODELS:
        predictor = BeatPredictor(model, device="cuda")
        for track in SMOKE:
            x = load_spectrogram(track, archive=specs)
            refs = load_annotation(track, frames=len(x))
            for group in GROUPS:
                events = predictor.predict_spectrogram(apply_mask(x, group))
                if group == "G0":
                    for actual, expected in zip(events, load_prediction(track, model), strict=True):
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
                rows.append(score(track, model, group, refs, events, baseline))
        print(model, "smoke OK", flush=True)
    save_csv(OUT / "smoke_check.csv", rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_model(model, tracks, specs, baseline, config):
    cache = ROOT / "weights/exp04_resume" / model
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    predictor = None
    arrays, rows = {}, []
    inferred = 0
    with np.load(PRED / f"{model}.npz") as original:
        for start in range(0, len(tracks), BLOCK):
            ids = tracks[start:start+BLOCK]
            block = cache / f"{start:04d}.npz"
            if not block.exists():
                if predictor is None:
                    predictor = BeatPredictor(model, device="cuda")
                batch = {}
                for track in ids:
                    x = load_spectrogram(track, archive=specs)
                    for group in MASKS:
                        pred = predictor.predict_spectrogram(apply_mask(x, group))
                        for kind, times in zip(EVENTS, pred, strict=True):
                            batch[f"{group}/{track}/{kind}s"] = times
                        inferred += 1
                save_archive(block, batch)
            with np.load(block) as z:
                for track in ids:
                    refs = load_annotation(track, frames=len(load_spectrogram(track, archive=specs)))
                    g0 = load_prediction(track, model, archive=original)
                    rows.append(score(track, model, "G0", refs, g0, baseline))
                    for group in MASKS:
                        keys = [f"{group}/{track}/{kind}s" for kind in EVENTS]
                        events = [z[k] for k in keys]
                        arrays.update(zip(keys, events))
                        rows.append(score(track, model, group, refs, events, baseline))
            print(f"{model} {start+len(ids)}/{len(tracks)}  {time.monotonic()-started:.1f}s", flush=True)
    dest = PRED.parent / "exp04"
    dest.mkdir(parents=True, exist_ok=True)
    save_archive(dest / f"{model}.npz", arrays)
    save_csv(OUT / f"{model}.csv", rows)
    config["completed"][model] = dict(rows=len(rows), new_predictions=inferred,
                                      elapsed_s=round(time.monotonic()-started, 2))
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="仅运行 3 首 × 6 权重 × 7 条件")
    args = parser.parse_args()
    os.environ["TORCH_HOME"] = str(ROOT / "weights")
    tracks = load_valid_tracks()
    baseline = pd.read_csv(METRICS / "per_track_metrics.csv", float_precision="round_trip")
    baseline = baseline.set_index(["track_id", "model"], verify_integrity=True)
    if len(tracks) != 993 or len(set(tracks)) != 993 or len(baseline) != 5958:
        raise ValueError("实验一曲目或结果不完整")
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(SPECT) as specs:
        smoke(specs, baseline)
        if args.smoke:
            return
        weights = ROOT / "weights/hub/checkpoints"
        config = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      precision="cuda autocast fp16", postprocessor="minimal", start_s=START,
                      tolerance_s=TOL, baseline="exp01", block=BLOCK, tracks=tracks,
                      channels={g: np.flatnonzero(keep_channels(g)).tolist() for g in GROUPS},
                      spect_sha256=sha(SPECT), inference_sha256=sha(ROOT / "src/model/inference.py"),
                      weights_sha256={m: sha(weights / f"beat_this-{m}.ckpt") for m in MODELS})
        manifest = ROOT / "weights/exp04_resume/manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError("输入或运行配置变化，请先另存旧 weights/exp04_resume")
        manifest.write_text(json.dumps(config))
        config["completed"] = {}
        rows = []
        for model in MODELS:
            rows.extend(run_model(model, tracks, specs, baseline, config))
        if len(rows) != 41706 or len({(r["track_id"], r["model"], r["group"]) for r in rows}) != 41706:
            raise ValueError("结果存在重复或缺失")
        save_csv(OUT / "per_track_metrics.csv", rows)
        print("Verified", len(rows), "rows")


if __name__ == "__main__":
    main()
