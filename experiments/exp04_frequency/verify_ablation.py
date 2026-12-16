"""独立复读第三阶段导出文件，按 mir_eval 匹配核验逐曲计数和得分。"""
import argparse

import mir_eval
import numpy as np
import pandas as pd

from src.common.io import (METRICS, MODELS, PRED, SPECT, load_annotation,
                           load_prediction, load_spectrogram, load_valid_tracks)
from src.dsp.evaluation import START, TOL
from src.dsp.frequency_mask import GROUPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    folder = METRICS.parent / "exp04"
    tracks = load_valid_tracks()
    with np.load(SPECT) as specs:
        refs = {t: load_annotation(t, frames=len(load_spectrogram(t, archive=specs)))
                for t in tracks}
    models = [args.model] if args.model else MODELS
    tables, checks = [], []
    for model in models:
        df = pd.read_csv(folder / f"{model}.csv", float_precision="round_trip")
        tables.append(df)
        expected = [(model, t, g) for t in tracks for g in GROUPS]
        if list(zip(df.model, df.track_id, df.group)) != expected:
            raise ValueError(f"{model} 逐曲表缺失、重复或顺序异常")
        max_error = 0
        with np.load(PRED / f"{model}.npz") as original, np.load(
                PRED.parent / "exp04" / f"{model}.npz") as masked:
            if len(masked.files) != len(tracks)*6*2:
                raise ValueError(f"{model} 预测数组数量异常")
            for row in df.itertuples():
                track = row.track_id
                if row.group == "G0":
                    events = load_prediction(track, model, archive=original)
                else:
                    events = [masked[f"{row.group}/{track}/{kind}"] for kind in ("beats", "downbeats")]
                for kind, truth, pred in zip(("beat", "downbeat"), refs[track], events):
                    if pred.ndim != 1 or not np.isfinite(pred).all() or (np.diff(pred) < 0).any():
                        raise ValueError((track, model, row.group, kind))
                    a, b = truth[truth >= START], pred[pred >= START]
                    tp = len(mir_eval.util.match_events(a, b, TOL))
                    expected = (tp, len(b)-tp, len(a)-tp, 2*tp/max(1, len(a)+len(b)),
                                tp/max(1, len(b)), tp/max(1, len(a)))
                    for name, value in zip(("tp", "fp", "fn", "f1", "precision", "recall"), expected):
                        error = abs(getattr(row, f"{kind}_{name}") - value)
                        if not error <= 1e-10:
                            raise ValueError((track, model, row.group, kind, name, error))
                        max_error = max(max_error, error)
        checks.append(dict(model=model, rows=len(df), event_checks=2*len(df), max_error=max_error))
        print(checks[-1], flush=True)
    if not args.model:
        combined = pd.read_csv(folder / "per_track_metrics.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(pd.concat(tables, ignore_index=True), combined, check_exact=True)
        pd.DataFrame(checks).to_csv(folder / "verification.csv", index=False)


if __name__ == "__main__":
    main()
