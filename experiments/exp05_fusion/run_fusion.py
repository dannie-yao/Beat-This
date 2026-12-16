"""python -m experiments.exp05_fusion.run_fusion"""
from contextlib import ExitStack
import numpy as np
import pandas as pd
from src.common.io import (ROOT, MODELS, PRED, SPECT, METRICS, load_annotation,
                           load_prediction, load_spectrogram, load_valid_tracks)
from src.dsp.evaluation import START
from src.dsp.spectral_flux import spectral_flux, onset_peaks
from src.model.fusion import correct, RADIUS, ALPHA

OUT = ROOT / "results/metrics/exp05"
PRED_OUT = ROOT / "results/predictions/exp05"


def pairs(ref, events, tol):
    # 与实验二相同的升序一一匹配，保留事件索引以比较相同配对。
    i = 0
    matches = {}
    for j, t in enumerate(events):
        if t < START:
            continue
        while i < len(ref) and ref[i] < t-tol:
            i += 1
        if i < len(ref) and ref[i] <= t+tol:
            matches[(i, j)] = abs(t-ref[i])*1000
            i += 1
    return matches


def compare(ref, before, after):
    ref = ref[ref >= START]
    stats = {"n":len(before), "moved":int((abs(after-before)>1e-10).sum())}
    for ms in (30, 50, 70):
        for key, events in (("before", before), ("after", after)):
            match = pairs(ref, events, ms/1000)
            stats[f"{key}_{ms}"] = 2*len(match)/max(1, len(ref)+(events>=START).sum())
            if key == "before":
                old = match
    common = sorted(old.keys() & match.keys())
    stats["paired"] = len(common)
    stats["lost_pairs"] = len(old)-len(common)
    stats["new_pairs"] = len(match)-len(common)
    errors = np.array([[old[k], match[k]] for k in common]).reshape(-1, 2)
    for j, key in enumerate(("before","after")):
        stats[key+"_mae_ms"] = errors[:, j].mean() if len(errors) else np.nan
        stats[key+"_median_ms"] = np.median(errors[:, j]) if len(errors) else np.nan
    return stats, errors


def main():
    tracks = load_valid_tracks()
    baseline = pd.read_csv(METRICS/"per_track_metrics.csv",float_precision="round_trip")
    baseline = baseline.set_index(["track_id","model"], verify_integrity=True)
    if len(set(tracks)) != 993 or len(tracks) != 993 or len(baseline) != 5958:
        raise ValueError("实验一曲目清单不完整")
    rows, arrays, errors = [], {m:{} for m in MODELS}, {}
    with ExitStack() as stack:
        specs = stack.enter_context(np.load(SPECT))
        archives = {m:stack.enter_context(np.load(PRED/f"{m}.npz")) for m in MODELS}
        for track in tracks:
            mel = load_spectrogram(track, archive=specs)
            flux = spectral_flux(mel)
            peaks, _ = onset_peaks(flux)
            refs = load_annotation(track, frames=len(mel))
            for m in MODELS:
                pred = load_prediction(track, m, archive=archives[m])
                fused = correct(*pred, peaks, flux)
                for kind, ref, a, b in zip(("beat","downbeat"), refs, pred, fused):
                    if len(a)!=len(b) or (np.diff(b)<=0).any() or (abs(b-a)>RADIUS*ALPHA+1e-10).any():
                        raise ValueError((track,m,kind))
                    stats, paired = compare(ref,a,b)
                    expected = baseline.at[(track,m),kind+"_f1"]
                    if not np.isclose(stats["before_70"],expected,atol=1e-10,rtol=0):
                        raise ValueError((track,m,kind,expected,stats))
                    rows.append(dict(track_id=track, model=m, family=m[:-1], event=kind, **stats))
                    arrays[m][f"{track}/{kind}s"] = b
                    errors.setdefault((m[:-1],kind),[]).append(paired)
    OUT.mkdir(exist_ok=True, parents=True)
    PRED_OUT.mkdir(exist_ok=True, parents=True)
    for m, vals in arrays.items():
        np.savez_compressed(PRED_OUT/f"{m}.npz", **vals)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"per_track.csv",index=False)
    fields = [f"{key}_{ms}" for ms in (30,50,70) for key in ("before","after")]
    df.groupby(["model","event"])[fields].mean().to_csv(OUT/"by_model.csv")
    summary, timing = [], []
    rng = np.random.default_rng(42)
    for (family,kind), group in df.groupby(["family","event"]):
        avg = group.groupby("track_id")[fields].mean()
        for ms in (30,50,70):
            x, y = avg[f"before_{ms}"], avg[f"after_{ms}"]
            delta = 100*(y-x).to_numpy()
            bootstrap = rng.choice(delta, (5000,len(delta))).mean(axis=1)
            low,high = np.percentile(bootstrap,[2.5,97.5])
            summary.append(dict(family=family,event=kind,ms=ms,before_pct=x.mean()*100,
                                after_pct=y.mean()*100,delta_pp=delta.mean(),lo95=low,hi95=high,
                                improved=(delta>1e-9).sum(),tied=(abs(delta)<=1e-9).sum(),
                                worse=(delta < -1e-9).sum()))
        e = np.concatenate(errors[family,kind])
        timing.append(dict(family=family,event=kind,events=group.n.sum(),moved=group.moved.sum(),
                           paired=len(e),lost=group.lost_pairs.sum(),gained=group.new_pairs.sum(),
                           mae_before=e[:,0].mean(),mae_after=e[:,1].mean(),
                           median_before=np.median(e[:,0]),median_after=np.median(e[:,1])))
    for name, data in (("summary",summary),("timing",timing)):
        table = pd.DataFrame(data)
        table.to_csv(OUT/f"{name}.csv",index=False)
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
