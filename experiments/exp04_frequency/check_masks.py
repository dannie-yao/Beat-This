"""实验四第二阶段。验证七组频谱，不加载模型。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.io import ROOT, FPS, load_spectrogram
from src.dsp.frequency_mask import apply_mask, keep_channels

TRACK = "gtzan_reggae_00051"
LABELS = ["完整频谱", "仅低频", "仅中频", "仅高频", "去低频", "去中频", "去高频"]
COLORS = ["#152c44", "#156785", "#c45320", "#397b61"]


def verify(x):
    # 独立使用第一阶段确认的通道范围，检查分组顺序和边界。
    idx = np.arange(128)
    low, mid, high = idx < 6, (idx >= 6) & (idx < 64), idx >= 64
    original = x.copy()
    outputs, rows = {}, []
    for i, expected in enumerate([idx >= 0, low, mid, high, ~low, ~mid, ~high]):
        group = f"G{i}"
        keep = keep_channels(group)
        np.testing.assert_array_equal(keep, expected)
        y = apply_mask(x, group)
        if y.shape != x.shape or y.dtype != x.dtype or np.shares_memory(x, y):
            raise AssertionError(f"{group} 输出形状、类型或内存独立性异常")
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(y[:, keep], original[:, keep])
        np.testing.assert_array_equal(y[:, ~keep], 0)
        outputs[group] = y
        rows.append(dict(track_id=TRACK, group=group, label=LABELS[i], frames=len(y),
                         kept_channels=keep.sum(), masked_channels=(~keep).sum(),
                         kept_max_abs_diff=np.abs(y[:, keep]-original[:, keep]).max(),
                         masked_nonzero=np.count_nonzero(y[:, ~keep])))
    for i in (1, 2, 3):
        np.testing.assert_array_equal(outputs[f"G{i}"] + outputs[f"G{i+3}"], original)
    np.testing.assert_array_equal(outputs["G1"] + outputs["G2"] + outputs["G3"], original)
    return outputs, pd.DataFrame(rows)


def draw(outputs, path):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "text.color": COLORS[0], "axes.labelcolor": COLORS[0],
                         "xtick.color": "#486174", "ytick.color": "#486174"})
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(3, 3, top=.79, bottom=.145, left=.071, right=.917,
                            wspace=.17, hspace=.58)
    fig.text(.047, .91, "同一段音乐，七种 Mel 频谱输入", fontsize=23, weight="bold")
    fig.text(.047, .848, f"{TRACK}    /    低频 30–200 Hz    ·    中频 200–2000 Hz    ·    高频 2000–11000 Hz",
             fontsize=14, color="#486174")
    for i, (group, y) in enumerate(outputs.items()):
        slot = grid[0, :] if i == 0 else grid[1+(i-1)//3, (i-1)%3]
        ax = fig.add_subplot(slot)
        im = ax.imshow(y.T, origin="lower", aspect="auto", cmap="magma",
                       vmin=0, vmax=9, interpolation="nearest",
                       extent=(-.5/FPS, (len(y)-.5)/FPS, -.5, 127.5))
        ax.set_xlim(0, (len(y)-1)/FPS)
        ax.set_xticks(np.arange(0, len(y)/FPS, 5 if i == 0 else 10))
        ax.set_yticks([0, 64, 127])
        ax.tick_params(length=0, pad=4)
        ax.spines[:].set_visible(False)
        if i in (0, 1, 4):
            ax.set_ylabel("Mel 通道")
        for boundary in (5.5, 63.5):
            ax.axhline(boundary, color="white", lw=.65, ls="--", alpha=.65)
        color = COLORS[0 if not i else 1+(i-1)%3]
        ax.set_title(f"{group}    {LABELS[i]}    ·    保留 {keep_channels(group).sum()} 个通道",
                     loc="left", color=color, fontsize=12, weight="bold", pad=7)
    cb = fig.colorbar(im, cax=fig.add_axes([.94, .145, .011, .645]), ticks=[0, 3, 6, 9])
    cb.outline.set_visible(False)
    cb.set_label("对数 Mel 幅度", labelpad=7)
    fig.text(.047, .045, "横轴为原曲时间（秒）。虚线标示频段边界，遮蔽通道置零。各图使用相同色标，同列上下两组互补。",
             fontsize=12, color="#486174")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    outputs, report = verify(load_spectrogram(TRACK))
    metrics = ROOT / "results/metrics/exp04"
    figures = ROOT / "results/figures/exp04"
    for folder in (metrics, figures):
        folder.mkdir(parents=True, exist_ok=True)
    report.to_csv(metrics / "mask_check.csv", index=False, encoding="utf-8-sig")
    draw(outputs, figures / "mask_comparison.png")
    print(report.drop(columns=["track_id", "label"]).to_string(index=False))


if __name__ == "__main__":
    main()
