"""实验四阶段四。F1 为 0～1，下降量及其差值为百分点。"""
import numpy as np
import pandas as pd

from src.common.io import METRICS, MODELS, load_valid_tracks
from src.dsp.frequency_mask import GROUPS

OUT = METRICS.parent / "exp04"
FAMILIES = ("final", "small")
EVENTS = ("beat", "downbeat")
SEED, REPEATS = 42, 5000
EPS = 1e-9


def read_scores():
    data = pd.read_csv(OUT / "per_track_metrics.csv", float_precision="round_trip")
    tracks = load_valid_tracks()
    if len(tracks) != 993 or len(set(tracks)) != 993:
        raise ValueError("有效曲目清单异常")
    index = pd.MultiIndex.from_product([tracks, MODELS, GROUPS], names=["track_id", "model", "group"])
    data = data.set_index(index.names, verify_integrity=True)
    if not data.index.symmetric_difference(index).empty:
        raise ValueError("曲目、权重和条件组合不完整")
    data = data.reindex(index)
    cols = [f"{event}_f1" for event in EVENTS]
    for event in EVENTS:
        counts = data[[f"{event}_{k}" for k in ("tp", "fp", "fn")]].to_numpy()
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1).any():
            raise ValueError("无效的事件计数")
        tp, fp, fn = counts.T
        np.testing.assert_allclose(data[event+"_f1"], 2*tp/np.maximum(1, 2*tp+fp+fn),
                                   rtol=0, atol=1e-10, equal_nan=False)
    original = pd.read_csv(METRICS / "per_track_metrics.csv", float_precision="round_trip")
    base = original.set_index(["track_id", "model"], verify_integrity=True)[cols]
    pd.testing.assert_frame_equal(data[cols].xs("G0", level="group").sort_index(),
                                  base.sort_index(), rtol=0, atol=1e-10)
    return data[cols].reset_index()


def paired_intervals(values):
    """每次抽取 993 首，所有条件、事件、模型共享曲目索引。"""
    rng = np.random.default_rng(SEED)
    n = len(values)
    means = np.empty((REPEATS, values.shape[1]))
    for start in range(0, REPEATS, 100):
        sample = means[start:start+100]
        idx = rng.integers(n, size=(len(sample), n))
        sample[:] = values[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def analyze(scores):
    cols = [f"{event}_f1" for event in EVENTS]
    scores["family"] = scores.model.str[:-1]
    by_model = scores.groupby(["group", "family", "model"])[cols].mean()
    by_group = by_model.groupby(level=["group", "family"])
    summary = by_group.mean().add_suffix("_mean").join(by_group.std(ddof=0).add_suffix("_std"))
    baseline = pd.read_csv(METRICS / "reproduction_summary.csv", index_col="family")
    np.testing.assert_allclose(summary.loc["G0"].to_numpy(),
                               baseline.loc[list(FAMILIES), summary.columns].to_numpy(),
                               atol=1e-12, rtol=0)
    tracks = scores.groupby(["track_id", "family", "group"])[cols].mean()
    for event in EVENTS:
        wide = tracks[event+"_f1"].unstack("group")
        tracks[event+"_drop_pp"] = wide.rsub(wide.G0, axis=0).stack()*100

    # 每个比较先在同一首曲目上相减，再对曲目求均值与区间。
    vectors, keys = [], []
    def add(metric, group, family, event, values, against="G0"):
        keys.append(dict(metric=metric, group=group, against=against, family=family, event=event))
        vectors.append(values)

    drop = {(f, e): tracks.xs(f, level="family")[e+"_drop_pp"].unstack("group")
            for f in FAMILIES for e in EVENTS}
    for g in GROUPS:
        if g == "G0":
            continue
        for f in FAMILIES:
            for e in EVENTS:
                add("drop", g, f, e, drop[f, e][g])
            add("event_gap", g, f, "downbeat-beat", drop[f, "downbeat"][g]-drop[f, "beat"][g])
        for e in EVENTS:
            add("model_gap", g, "small-final", e, drop["small", e][g]-drop["final", e][g])
    for g, h in [("G5", "G4"), ("G5", "G6"), ("G6", "G4")]:
        for (f, e), d in drop.items():
            add("removal_gap", g, f, e, d[g]-d[h], h)
    matrix = pd.concat(vectors, axis=1).to_numpy()
    lo, hi = paired_intervals(matrix)
    stats = pd.DataFrame(keys)
    stats["n_tracks"] = len(matrix)
    stats["mean_pp"] = matrix.mean(axis=0)
    stats["ci95_low_pp"], stats["ci95_high_pp"] = lo, hi
    stats["median_pp"] = np.median(matrix, axis=0)
    stats["positive"] = (matrix > EPS).sum(axis=0)
    stats["tie"] = (np.abs(matrix) <= EPS).sum(axis=0)
    stats["negative"] = (matrix < -EPS).sum(axis=0)
    stats["bootstrap_repeats"], stats["seed"] = REPEATS, SEED
    for name, table in [("model_f1", by_model.reset_index()), ("group_summary", summary.reset_index()),
                        ("track_drops", tracks.reset_index()), ("paired_effects", stats)]:
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(stats.loc[stats.group.isin(["G4","G5","G6"]), stats.columns[:9]].round(3).to_string(index=False))


if __name__ == "__main__":
    analyze(read_scores())
