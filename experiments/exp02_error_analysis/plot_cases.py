"""阶段四：在同一时间轴上比较官方 log-Mel、人工标注和六组预测。"""
import csv
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "data"
RESULTS = ROOT / "results"
OUT = RESULTS / "figures" / "exp02" / "cases"
MODELS = ("final0", "final1", "final2", "small0", "small1", "small2")
FPS, START, TOL = 50, 5, .070
INK, BLUE, ORANGE, RED, MUTED = "#152c44", "#116783", "#bd521d", "#c12046", "#486174"


def match(reference, prediction):
    """有序序列从左到右匹配最早可用事件，最大化一一匹配数。"""
    hit = np.zeros(len(prediction), dtype=bool)
    i = 0
    for j, t in enumerate(prediction):
        # 与 mir_eval 一致，直接比较窗口端点，避免恰好 70 ms 时相减舍入。
        while i < len(reference) and reference[i] < t - TOL:
            i += 1
        if i < len(reference) and reference[i] <= t + TOL:
            hit[j] = True
            i += 1
    return hit, 2 * hit.sum() / max(1, len(reference) + len(prediction))


def load_case(row, specs, archives):
    track = row["track_id"]
    mel = specs[f"{track}/track"].astype(np.float32)
    if mel.ndim != 2 or mel.shape[1] != 128 or not np.isfinite(mel).all():
        raise ValueError(f"{track} 频谱异常")
    annotation = DATA / "annotations/gtzan/annotations/beats" / f"{track}.beats"
    times, numbers = np.loadtxt(annotation).T
    valid = (times >= START) & (times < len(mel) / FPS)
    times, numbers = times[valid], numbers[valid].astype(int)
    refs = (times, times[numbers == 1])
    predictions = {}
    for model, archive in archives.items():
        streams = []
        for kind, reference in zip(("beat", "downbeat"), refs):
            events = archive[f"{track}/{kind}s"]
            if not np.isfinite(events).all() or np.any(np.diff(events) < 0):
                raise ValueError(f"{track} {model} {kind} 时间序列异常")
            events = events[events >= START]
            hit, f1 = match(reference, events)
            expected = float(row[f"{model}_{kind}_f1"])
            if not np.isclose(f1, expected, rtol=0, atol=1e-10):
                raise ValueError(f"{track} {model} {kind} 复算 {f1} 与记录 {expected} 不一致")
            streams.append((events, hit, f1))
        predictions[model] = streams
    return mel, times, numbers, predictions


def draw(row, mel, times, numbers, predictions, zoom=False):
    end = 17 if zoom else len(mel) / FPS
    fig = plt.figure(figsize=(16, 9))
    left, width = .092, .731
    fig.text(.04, .921, f"{row['case_id']}   /   {row['track_id']}", fontsize=22, weight="bold")
    fig.text(.04, .867, f"节拍与小节首拍对照     ·     {'局部放大' if zoom else '完整评测区间'}     ·     50 帧/秒",
             color=MUTED, fontsize=13)
    handles = [
        Line2D([], [], marker="|", ms=13, mew=1.7, color=INK, ls="", label="节拍"),
        Line2D([], [], marker="D", ms=6, color=INK, ls="", label="首拍"),
        Line2D([], [], marker="D", ms=6, mec=RED, mew=1.6, mfc="white", ls="", label="未匹配的预测首拍"),
        Line2D([], [], color=MUTED, ls="--", lw=1, label="人工首拍参考线"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.97, .947),
               frameon=False, ncol=4, columnspacing=1.1, handletextpad=.3, fontsize=12)
    spec = fig.add_axes([left, .575, width, .237])
    ax = fig.add_axes([left, .16, width, .415], sharex=spec)
    half = .5 / FPS
    img = spec.imshow(mel.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=9,
                      extent=(-half, (len(mel)-.5)/FPS, -.5, 127.5), interpolation="nearest")
    spec.set_yticks([0, 32, 64, 96, 127])
    spec.set_ylabel("Mel 频带", labelpad=9)
    spec.tick_params(axis="x", bottom=False, labelbottom=False)
    cb = fig.colorbar(img, cax=fig.add_axes([.865, .583, .012, .212]), ticks=[0, 3, 6, 9])
    cb.outline.set_visible(False)
    cb.set_label("对数 Mel 幅度", labelpad=8)
    for panel in (spec, ax):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=7)
    ax.set(xlim=(START, end), ylim=(-.5, 6.5), xlabel="时间（秒）")
    ax.set_xticks(np.arange(START, end + .001, 1 if zoom else 2.5))
    ax.set_yticks([])
    for lo, hi, fill in [(-.5, 2.5, "#fff5ed"), (2.5, 5.5, "#eef7fa"), (5.5, 6.5, "#edf0f4")]:
        ax.axhspan(lo, hi, color=fill, lw=0)
    db = times[numbers == 1]
    spec.vlines(db, -.5, 127.5, color="white", lw=1, ls="--", alpha=.85)
    ax.vlines(db, -.5, 6.5, color=MUTED, lw=.85, ls="--", alpha=.6)
    for col, title in zip((1.067, 1.161), ("节拍", "首拍")):
        ax.text(col, 6, title, transform=ax.get_yaxis_transform(), ha="center", va="center",
                weight="bold", fontsize=12)
    for level, model in enumerate(("人工标注", *MODELS)):
        y = 6 - level
        color = INK if level == 0 else BLUE if level <= 3 else ORANGE
        ax.text(-.012, y, model, transform=ax.get_yaxis_transform(), ha="right",
                va="center", color=color, weight="bold", fontsize=12)
        if not level:
            beats, downs, hit = times, db, np.ones(len(db), dtype=bool)
            if zoom:
                for t, number in zip(times, numbers):
                    if START <= t <= end:
                        ax.text(t, y+.21, str(number), ha="center", fontsize=9, color=INK)
        else:
            (beats, _, bf), (downs, hit, df) = predictions[model]
            for col, score in zip((1.067, 1.161), (bf, df)):
                ax.text(col, y, f"{score:.2%}", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color=color, fontsize=12)
        ax.hlines(y, START, end, lw=.6, color=color, alpha=.22)
        ax.vlines(beats, y-.23, y+.17 if zoom and not level else y+.23,
                  color=color, lw=1.35)
        visible = downs <= end
        downs, hit = downs[visible], hit[visible]
        ax.scatter(downs[hit], np.full(hit.sum(), y), marker="D", color=color, s=35,
                   clip_on=False, zorder=4)
        ax.scatter(downs[~hit], np.full((~hit).sum(), y), marker="D", edgecolor=RED,
                   facecolor="white", linewidth=1.5, s=36, clip_on=False, zorder=4)
    fig.text(.04, .04, "右侧为第 5 秒起完整评测区间的 F1。首拍按 ±70 毫秒一一匹配。沿虚线向下读，可检查各模型是否在同一位置报出首拍。",
             color=MUTED, fontsize=12)
    suffix = "_zoom" if zoom else ""
    path = OUT / f"{row['case_id']}_{row['track_id']}{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path.name)


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    with (RESULTS / "metrics/exp02/selected_cases.csv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f))
    if len(cases) != 6 or len({r["track_id"] for r in cases}) != 6:
        raise ValueError("需要六首不同的曲目，请先运行 plot_scatter.py")
    with ExitStack() as stack:
        specs = stack.enter_context(np.load(DATA / "audio/spectrograms/gtzan.npz"))
        archives = {m: stack.enter_context(np.load(RESULTS / "predictions/exp01" / f"{m}.npz"))
                    for m in MODELS}
        checked = [(row, load_case(row, specs, archives)) for row in cases]
    OUT.mkdir(parents=True, exist_ok=True)
    for row, data in checked:
        draw(row, *data)
        draw(row, *data, zoom=True)


if __name__ == "__main__":
    main()
