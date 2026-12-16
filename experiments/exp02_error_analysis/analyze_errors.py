"""实验二阶段五。区分节拍未命中、首拍判别错误与逐小节持续错位。"""
import csv
from contextlib import ExitStack

import numpy as np
import pandas as pd

from plot_cases import DATA, RESULTS, MODELS, TOL, load_case, INK, MUTED, BLUE, ORANGE, plt
from matplotlib.patches import Patch, Rectangle

OUT = RESULTS / "metrics/exp02"
MIN_RUN = 3


def nearest(events, times):
    distance = np.abs(events[:, None] - times)
    idx = distance.argmin(axis=1)
    valid = (events - TOL <= times[idx]) & (times[idx] <= events + TOL)
    return idx, valid, distance[np.arange(len(events)), idx]


def analyze(key, times, numbers, streams):
    (beats, bh, bf), (downs, dh, df) = streams
    starts = np.flatnonzero(numbers == 1)
    # 真实拍间距超过两倍容差，每个命中只能归于一个真实拍。
    if np.any(np.diff(times) <= 2*TOL) or not np.isin(downs, beats).all():
        raise ValueError(f"需检查拍间距或首拍对齐 {key}")
    idx, _, distance = nearest(beats, times)
    beat_found = np.zeros(len(times), bool)
    beat_found[idx[bh]] = True
    pos, valid, _ = nearest(downs, times)
    positions = np.where(valid, numbers[pos], 0)
    down_found = np.zeros(len(times), bool)
    down_found[pos[dh]] = True
    missing = (numbers == 1) & ~down_found
    summary = dict(**key, beat_f1=bf, downbeat_f1=df,
                   beat_tp=bh.sum(), beat_fp=(~bh).sum(), beat_fn=len(times)-bh.sum(),
                   downbeat_tp=dh.sum(), downbeat_fp=(~dh).sum(), downbeat_fn=missing.sum(),
                   fn_beat_missing=(missing & ~beat_found).sum(),
                   fn_beat_present=(missing & beat_found).sum(),
                   fp_off_beat=(positions == 0).sum(),
                   fp_duplicate=((positions == 1) & ~dh).sum(),
                   median_nearest_beat_ms=1000*np.median(distance) if len(beats) else np.nan)
    for p in (2, 3, 4):
        summary[f"fp_on_{p}"] = (positions == p).sum()
    if (summary["downbeat_fn"] != len(starts)-dh.sum() or
            summary["downbeat_fp"] != sum(v for k, v in summary.items() if k.startswith("fp_"))):
        raise ValueError(f"首拍错误计数不一致 {key}")

    bars = []
    for bar, (i, j) in enumerate(zip(starts, starts[1:]), 1):
        if numbers[i:j].tolist() != [1, 2, 3, 4]:
            raise ValueError(f"仅支持连续四拍小节 {key} {bar}")
        # 将提前不超过 70 ms 的预测归给即将开始的小节。
        mask = (downs + TOL >= times[i]) & (downs + TOL < times[j])
        ps = positions[mask]
        if not len(ps):
            state = "missing"
        elif len(ps) > 1:
            state = "multiple"
        else:
            state = ("off_beat", "correct", "shift_2", "shift_3", "shift_4")[ps[0]]
        bars.append(dict(**key, bar=bar, start_s=times[i], end_s=times[j],
                         beat_misses=(~beat_found[i:j]).sum(), downbeat_hit=down_found[i],
                         predictions="|".join(f"{t:.3f}" for t in downs[mask]),
                         positions="|".join(map(str, ps)), state=state))
    runs = []
    first = 0
    while first < len(bars):
        last = first + 1
        state = bars[first]["state"]
        while last < len(bars) and bars[last]["state"] == state:
            last += 1
        if state.startswith("shift_") and last-first >= MIN_RUN:
            runs.append(dict(**key, position=int(state[-1]), first_bar=first+1, last_bar=last,
                             length=last-first, start_s=bars[first]["start_s"],
                             end_s=bars[last-1]["end_s"]))
        first = last
    summary["bars"] = len(bars)
    for state in ("correct", "multiple", "missing", "off_beat", "shift_2", "shift_3", "shift_4"):
        summary[f"bars_{state}"] = sum(b["state"] == state for b in bars)
    summary["persistent_runs"] = len(runs)
    summary["persistent_bars"] = sum(r["length"] for r in runs)
    return summary, bars, runs


def draw_bars(details):
    palette = {"correct": ("#c4e6e3", "首拍正确"), "shift_3": ("#cf5234", "错认第三拍"),
               "multiple": ("#f8cb72", "首拍多报"), "off_beat": ("#8898b7", "未对齐节拍"),
               "missing": ("#e5e8ed", "无首拍预测"), "shift_2": ("#a84577", "错认第二拍"),
               "shift_4": ("#733969", "错认第四拍")}
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "text.color": INK, "xtick.color": MUTED})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.subplots_adjust(left=.078, right=.98, bottom=.15, top=.77, hspace=.56, wspace=.33)
    fig.text(.035, .91, "六首曲目逐小节对照：首拍报在了哪里？", fontsize=23, weight="bold")
    handles = [Patch(color=c, label=name) for state, (c, name) in palette.items()
               if state in set(details.state)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.027, .89),
               ncol=len(handles), fontsize=12, frameon=False)
    for ax, (case, data) in zip(axes.flat, details.groupby("case_id")):
        count = data.bar.max()
        ax.set_title(f"{case}   /   {data.track_id.iloc[0].removeprefix('gtzan_')}",
                     loc="left", fontsize=14, weight="bold", pad=10)
        ax.set(xlim=(.5, count+.5), ylim=(5.5, -.5), xticks=range(1, count+1), yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for i, name in enumerate(MODELS):
            ax.text(-.025, i, name, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", color=BLUE if i < 3 else ORANGE, fontsize=11)
        for row in data.itertuples():
            ax.add_patch(Rectangle((row.bar-.48, MODELS.index(row.model)-.46), .96, .92,
                                   color=palette[row.state][0], lw=0))
        ax.axhline(2.5, color="white", lw=3)
    fig.text(.035, .045, "横轴为第 5 秒后完整小节的序号。每格对应一组权重的一个小节。多报指同一小节预测了多个首拍，即使其中一个正确也记作多报。",
             color=MUTED, fontsize=12)
    output = RESULTS / "figures/exp02"
    output.mkdir(exist_ok=True, parents=True)
    fig.savefig(output / "bar_errors.png", dpi=160)
    plt.close(fig)


def main():
    summaries, details, episodes = [], [], []
    with (OUT / "selected_cases.csv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f))
    if len(cases) != 6 or len({r["track_id"] for r in cases}) != 6:
        raise ValueError("需要六首不同曲目")
    with ExitStack() as stack:
        specs = stack.enter_context(np.load(DATA / "audio/spectrograms/gtzan.npz"))
        archives = {m: stack.enter_context(np.load(RESULTS / "predictions/exp01" / f"{m}.npz"))
                    for m in MODELS}
        for row in cases:
            _, times, numbers, predictions = load_case(row, specs, archives)
            for model, streams in predictions.items():
                key = dict(case_id=row["case_id"], track_id=row["track_id"], model=model)
                summary, bars, runs = analyze(key, times, numbers, streams)
                summaries.append(summary)
                details.extend(bars)
                episodes.extend(runs)
    draw_bars(pd.DataFrame(details))
    for name, rows in (("case_errors", summaries), ("bar_errors", details),
                       ("persistent_offsets", episodes)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, len(rows))


if __name__ == "__main__":
    main()
