"""实验二：逐曲比较三组权重的平均 F1。F1 为 0~1，差值为 Final 减 Small（百分点）。"""
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = Path(__file__).resolve().parents[2] / "results" / "metrics"
TASKS = ("beat", "downbeat")
FAMILIES = ("final", "small")
EPS_PP = 1e-9


def compare_tracks():
    tracks = pd.read_csv(METRICS / "exp01" / "valid_tracks.csv")["track_id"]
    if len(tracks) != 993 or tracks.nunique() != 993:
        raise ValueError("需要 993 个不同的有效曲目编号")
    models = [f"{family}{i}" for family in FAMILIES for i in range(3)]
    expected = pd.MultiIndex.from_product([tracks, models], names=["track_id", "model"])
    scores = pd.read_csv(METRICS / "exp01" / "per_track_metrics.csv", float_precision="round_trip")
    scores = scores.set_index(["track_id", "model"], verify_integrity=True)
    scores = scores[[f"{task}_f1" for task in TASKS]]
    if not scores.index.symmetric_difference(expected).empty:
        raise ValueError("曲目或模型与实验一的六组权重不一致")
    if not ((scores >= 0) & (scores <= 1)).all().all():
        raise ValueError("F1 缺失或超出 [0, 1]")

    baseline = pd.read_csv(METRICS / "exp01" / "reproduction_summary.csv", index_col="family")
    result = pd.DataFrame(index=pd.Index(tracks))
    for task in TASKS:
        wide = scores[f"{task}_f1"].unstack("model")
        for family in FAMILIES:
            mean = wide[[f"{family}{i}" for i in range(3)]].mean(axis=1)
            reference = baseline.loc[family, f"{task}_f1_mean"]
            if not np.isclose(mean.mean(), reference, atol=1e-12, rtol=0):
                raise ValueError(f"{family} {task} 均值与实验一不一致")
            result[f"{family}_{task}_f1"] = mean
        diff = 100 * (result[f"final_{task}_f1"] - result[f"small_{task}_f1"])
        diff = diff.mask(diff.abs() < EPS_PP, 0.0)
        result[f"delta_{task}_pp"] = diff
        result[f"abs_delta_{task}_pp"] = diff.abs()
    return result.reset_index()


def summarize(tracks):
    stats, outcomes, thresholds = [], [], []
    labels = {}
    order = ["final_better", "tie", "small_better"]
    for task in TASKS:
        diff = tracks[f"delta_{task}_pp"]
        stats.append(dict(task=task, count=len(diff),
                          final_mean_f1=tracks[f"final_{task}_f1"].mean(),
                          small_mean_f1=tracks[f"small_{task}_f1"].mean(),
                          mean_pp=diff.mean(), mean_abs_pp=diff.abs().mean(),
                          std_pp=diff.std(ddof=1), min_pp=diff.min(),
                          q25_pp=diff.quantile(.25), median_pp=diff.median(),
                          q75_pp=diff.quantile(.75), max_pp=diff.max()))
        labels[task] = np.sign(diff).map({1: "final_better", 0: "tie", -1: "small_better"})
        for label in order:
            count = int((labels[task] == label).sum())
            outcomes.append(dict(task=task, outcome=label, count=count,
                                 percent=100 * count / len(diff)))
        for threshold in (1, 5, 10, 20):
            # 避免 10 个百分点因浮点误差表示为 9.999999999999998 而漏计。
            count = int((diff.abs() >= threshold - EPS_PP).sum())
            thresholds.append(dict(task=task, abs_delta_at_least_pp=threshold,
                                   count=count, percent=100 * count / len(diff)))
    joint = pd.crosstab(labels["beat"], labels["downbeat"])
    joint = joint.reindex(index=order, columns=order, fill_value=0)
    return {
        "summary_statistics": pd.DataFrame(stats),
        "model_comparison": pd.DataFrame(outcomes),
        "threshold_analysis": pd.DataFrame(thresholds),
        "joint_analysis": joint.add_prefix("downbeat_").rename_axis("beat_outcome").reset_index(),
    }


def main():
    tracks = compare_tracks()
    tables = {"track_comparison": tracks, **summarize(tracks)}
    output = METRICS / "exp02"
    output.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(tables["summary_statistics"].to_string(index=False))
    print(tables["joint_analysis"].to_string(index=False))
    print(output)


if __name__ == "__main__":
    main()
