"""python -m experiments.exp02_error_analysis.verify_f1"""
from contextlib import ExitStack
import numpy as np
import pandas as pd
from src.common.io import (SPECT, PRED, MODELS, METRICS, load_valid_tracks,
                           load_spectrogram, load_annotation, load_prediction)
from src.dsp.evaluation import evaluate_events


def main():
    ids = load_valid_tracks()
    scores = pd.read_csv(METRICS / "per_track_metrics.csv", float_precision="round_trip")
    scores = scores.set_index(["track_id", "model"], verify_integrity=True)
    if len(set(ids)) != 993 or len(ids) != 993 or len(scores) != len(ids)*len(MODELS):
        raise ValueError("实验一曲目或权重数不符")
    rows = []
    with ExitStack() as stack:
        specs = stack.enter_context(np.load(SPECT))
        archives = {m: stack.enter_context(np.load(PRED / f"{m}.npz")) for m in MODELS}
        for track in ids:
            refs = load_annotation(track, frames=len(load_spectrogram(track, archive=specs)))
            for model in MODELS:
                events = load_prediction(track, model, archive=archives[model])
                for kind, ref, pred in zip(("beat", "downbeat"), refs, events):
                    f1 = evaluate_events(ref, pred)["f1"]
                    err = abs(f1 - scores.at[(track, model), kind+"_f1"])
                    if not np.isfinite(err) or err > 1e-10:
                        raise ValueError((track, model, kind, err))
                    rows.append((model, kind, err))
    report = pd.DataFrame(rows, columns=["model", "event", "abs_error"])
    summary = report.groupby(["model", "event"]).abs_error.agg(["size", "max"])
    out = METRICS.parent / "exp02"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "f1_verification.csv")
    print(summary, len(rows))


if __name__ == "__main__":
    main()
