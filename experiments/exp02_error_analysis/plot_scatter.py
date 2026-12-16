"""实验二第二、三阶段。全样本相关分析、六首案例筛选和标注。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(__file__).resolve().parents[2] / "results"
DATA = RESULTS / "metrics" / "exp02"
OUT = RESULTS / "figures" / "exp02"
INK, BLUE, ORANGE, MUTED = "#152c44", "#136b87", "#c45320", "#486174"
SEED, REPEATS = 42, 5000


def correlations(x, y):
    # 每次抽取一组曲目下标，两列同步抽取；重算平均秩以处理并列值。
    rng = np.random.default_rng(SEED)
    samples = []
    for start in range(0, REPEATS, 100):
        idx = rng.integers(len(x), size=(min(100, REPEATS - start), len(x)))
        a, b = x[idx], y[idx]
        r = stats.pearsonr(a, b, axis=1).statistic
        rho = stats.pearsonr(stats.rankdata(a, axis=1), stats.rankdata(b, axis=1),
                             axis=1).statistic
        samples.append(np.column_stack([r, rho]))
    intervals = np.percentile(np.vstack(samples), [2.5, 97.5], axis=0)
    rows = []
    for i, (method, test) in enumerate([("Pearson", stats.pearsonr), ("Spearman", stats.spearmanr)]):
        coef, p = test(x, y)
        rows.append(dict(method=method, n=len(x), coefficient=coef, p_two_sided=p,
                         ci95_low=intervals[0, i], ci95_high=intervals[1, i],
                         bootstrap_repeats=REPEATS, seed=SEED))
    return pd.DataFrame(rows)


def draw(x, y, table):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 12,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(14, 7.875))
    fig.text(.055, .9, "轻量模型的首拍得分下降时，节拍得分也会下降吗？", fontsize=23, weight="bold")
    fig.text(.055, .835, f"GTZAN  /  {len(x)} 首曲目  /  每种模型先对三组权重取平均，再计算 Final − Small（百分点）",
             fontsize=13, color=MUTED)
    ax = fig.add_axes([.093, .185, .485, .58])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e2eaf0")
    ax.axhline(0, color="#8196a6", lw=1)
    ax.axvline(0, color="#8196a6", lw=1)
    focus = (y > 0) & (x <= 0)
    for mask, color in [(~focus, BLUE), (focus, ORANGE)]:
        ax.scatter(x[mask], y[mask], s=23, alpha=.58, color=color, linewidths=0)
    ax.set(xlim=(-40, 62), ylim=(-62, 62), xlabel="节拍 F1 差值（百分点）",
           ylabel="首拍 F1 差值（百分点）")
    ax.annotate(f"原点重合 {sum((x == 0) & (y == 0))} 首", (0, 0), (25, -37),
                arrowprops={"arrowstyle": "-", "color": MUTED}, color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    n = sum(y > 0)
    fig.text(.635, .72, f"在首拍得分下降的 {n} 首中", fontsize=16, weight="bold")
    fig.text(.63, .608, f"{focus.sum()/n:.2%}", color=ORANGE, fontsize=36, weight="bold")
    fig.text(.635, .553, f"节拍得分持平或提升（橙色，{focus.sum()} 首）", fontsize=13)
    fig.text(.635, .492, f"持平 {sum((x == 0) & focus)} 首    提升 {sum((x < 0) & focus)} 首    下降 {sum((x > 0) & (y > 0))} 首",
             color=MUTED)
    fig.text(.635, .37, "全部曲目的相关性", fontsize=16, weight="bold")
    fig.text(.635, .313, "相关系数及 95% 置信区间", color=MUTED)
    for i, row in enumerate(table.itertuples()):
        h = .25 - i * .065
        fig.text(.635, h, row.method, color=BLUE, weight="bold")
        fig.text(.748, h, f"{row.coefficient:.3f}    [{row.ci95_low:.3f}, {row.ci95_high:.3f}]")
    fig.text(.055, .045, "正值表示轻量模型得分下降，负值表示提升。每个点代表一首曲目，重合点保留原坐标。置信区间按曲目成对自助抽样计算。",
             color=MUTED, fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "scatter.png", dpi=180)
    plt.close(fig)


def select_cases(df):
    ranked = df.sort_values("track_id").copy()
    ranked["abs_delta_downbeat_pp"] = ranked.delta_downbeat_pp.abs()
    top = ranked.nlargest(3, "abs_delta_downbeat_pp")
    ties = ranked[ranked.delta_downbeat_pp == 0]
    if len(ties) < 3 or top.abs_delta_downbeat_pp.min() == 0:
        raise ValueError("当前数据不满足三首非零差及三首零差对照的筛选条件")
    shared = (ties.final_downbeat_f1 + ties.small_downbeat_f1) / 2
    controls = []
    for target in (1, .5, 0):
        controls.append((shared.drop(controls) - target).abs().idxmin())
    cases = pd.concat([top, ties.loc[controls]]).reset_index(drop=True)
    cases.insert(0, "case_id", ["A1", "A2", "A3", "B1", "B2", "B3"])
    cases.insert(1, "selection", ["largest_abs_gap"] * 3 +
                 ["tie_near_100pct", "tie_near_50pct", "tie_near_0pct"])
    scores = pd.read_csv(DATA.parent / "exp01" / "per_track_metrics.csv")
    subset = scores[scores.track_id.isin(cases.track_id)]
    wide = subset.pivot(index="track_id", columns="model", values=["beat_f1", "downbeat_f1"])
    for task in ("beat_f1", "downbeat_f1"):
        for family in ("final", "small"):
            models = [f"{family}{i}" for i in range(3)]
            values = wide[task].loc[cases.track_id, models].reset_index(drop=True)
            if values.isna().any().any() or not np.allclose(
                    values.mean(axis=1), cases[f"{family}_{task}"], atol=1e-12, rtol=0):
                raise ValueError("案例逐权重得分与逐曲表不一致")
            cases = cases.join(values.add_suffix("_" + task))
    return cases


def draw_cases(x, y, cases, table):
    fig = plt.figure(figsize=(14, 7.875))
    fig.text(.05, .9, "首拍差距最大的三首歌，轻量模型的节拍得分都没有下降",
             fontsize=22, weight="bold")
    fig.text(.05, .835, f"GTZAN  /  {len(x)} 首曲目    ·    差值为 Final − Small（百分点）    ·    每种模型取三组权重的平均 F1",
             fontsize=13, color=MUTED)
    ax = fig.add_axes([.085, .19, .43, .57])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e2eaf0")
    ax.axhline(0, color="#8196a6", lw=1)
    ax.axvline(0, color="#8196a6", lw=1)
    ax.scatter(x, y, color="#7993a6", s=18, alpha=.52, linewidths=0)
    ax.set(xlim=(-40, 62), ylim=(-62, 65), xlabel="节拍 F1 差值（百分点）",
           ylabel="首拍 F1 差值（百分点）")
    for i, (color, pos, title) in enumerate([
            (ORANGE, (21, 46), "首拍绝对差最大"),
            (BLUE, (27, -28), "首拍得分持平")]):
        group = cases.iloc[i*3:i*3+3]
        ax.scatter(group.delta_beat_pp, group.delta_downbeat_pp, s=82, color=color,
                   edgecolor="white", lw=1, zorder=3)
        code = "AB"[i]
        ax.annotate(f"{code}1–{code}3", (group.delta_beat_pp.mean(), group.delta_downbeat_pp.mean()),
                    pos, color=color, weight="bold", arrowprops=dict(arrowstyle="-", color=color),
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
        top = .727 - i*.296
        fig.text(.56, top, f"{code}    {title}", fontsize=15, color=color, weight="bold")
        cols = [.755, .823, .89, .958]
        fig.text(.56, top-.055, "曲目编号（省略 gtzan_）", fontsize=10, color=MUTED)
        for col, label in zip(cols, ["节拍差", "首拍差", "Final %", "Small %"]):
            fig.text(col, top-.055, label, ha="right", fontsize=10, color=MUTED)
        for j, row in enumerate(group.itertuples()):
            h = top-.11-.052*j
            fig.text(.56, h, row.case_id, weight="bold", color=color)
            fig.text(.59, h, row.track_id.removeprefix("gtzan_"), fontsize=11)
            for col, value in zip(cols, [row.delta_beat_pp, row.delta_downbeat_pp,
                                         100*row.final_downbeat_f1, 100*row.small_downbeat_f1]):
                fig.text(col, h, f"{value:.2f}", ha="right", fontsize=11)
    fig.text(.56, .13, "末两列为首拍 F1。B1 与 B2 在原点重合。", fontsize=11, color=MUTED)
    r, rho = table.coefficient
    fig.text(.05, .045, f"全样本相关性    Pearson r = {r:.4f}    ·    Spearman ρ = {rho:.4f}        |        零差对照按共同首拍 F1 最接近 100%、50%、0% 各取一首。",
             fontsize=11, color=MUTED)
    fig.savefig(OUT / "scatter_cases.png", dpi=180)
    plt.close(fig)


def main():
    df = pd.read_csv(DATA / "track_comparison.csv", float_precision="round_trip")
    ids = pd.read_csv(DATA.parent / "exp01" / "valid_tracks.csv").track_id
    if len(df) != 993 or df.track_id.nunique() != 993 or set(df.track_id) != set(ids):
        raise ValueError("逐曲表与实验一有效曲目不一致")
    x, y = df[["delta_beat_pp", "delta_downbeat_pp"]].to_numpy().T
    for task, values in [("beat", x), ("downbeat", y)]:
        expected = 100 * (df[f"final_{task}_f1"] - df[f"small_{task}_f1"])
        if not np.isfinite(values).all() or not np.allclose(values, expected, rtol=0, atol=1e-9):
            raise ValueError(f"{task} 差值无效，请重新运行 analyze_tracks.py")
    cases = select_cases(df)
    table = correlations(x, y)
    draw(x, y, table)
    draw_cases(x, y, cases, table)
    cases.to_csv(DATA / "selected_cases.csv", index=False, encoding="utf-8-sig")
    table.to_csv(DATA / "correlation.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
