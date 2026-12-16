"""实验四第一阶段。运行 python -m experiments.exp04_frequency.check_bands。"""
import os
from src.common.io import ROOT

# 部分环境的依赖安装目录只读，Numba 使用项目内已忽略的缓存目录。
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "__pycache__" / "numba"))
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from beat_this.preprocessing import LogMelSpect
from src.dsp.features import mel_edges_hz, mel_filters
from src.dsp.frequency_bands import BANDS, CUTS_HZ, band_indices, channel_bands

COLORS = ("#156785", "#c45320", "#397b61")
INK = "#152c44"


def verify(edges, groups):
    reference = librosa.mel_frequencies(n_mels=130, fmin=30, fmax=11000, htk=False)
    np.testing.assert_allclose(edges, reference, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(band_indices([199.99, 200, 1999.99, 2000]), [0, 1, 1, 2])
    np.testing.assert_array_equal(groups, np.repeat([0, 1, 2], [6, 58, 64]))
    official = LogMelSpect().spect_class.mel_scale.fb.detach().cpu().numpy()
    ours = mel_filters()
    np.testing.assert_allclose(ours, official, rtol=0, atol=1e-4)
    print("Max center error (Hz):", np.max(abs(edges[1:-1]-reference[1:-1])))
    print("Max filter weight error:", np.max(abs(official-ours)))


def draw(edges, groups, path):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "font.size": 11})
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 2, left=.073, right=.966, top=.773, bottom=.17,
                            hspace=.72, wspace=.15, height_ratios=[1.3, 1])
    fig.text(.05, .906, "128 个 Mel 通道如何划分低、中、高频？", fontsize=24, weight="bold")
    fig.text(.05, .84, "按三角滤波器的中心频率分组    /    Slaney 标度    /    通道从 0 编号    /    横轴为对数频率",
             color="#486174", fontsize=14)
    for panel, (slot, limits) in enumerate(zip([grid[0, :], grid[1, 0], grid[1, 1]],
                                              [(30, 11000), (100, 300), (1750, 2250)])):
        ax = fig.add_subplot(slot)
        ax.set_xscale("log")
        ax.set(xlim=limits, ylim=(0, 1.17), yticks=[0, .5, 1], xlabel="频率（Hz）")
        ax.minorticks_off()
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e2eaf0")
        ax.set_axisbelow(True)
        if panel != 2:
            ax.set_ylabel("滤波器权重")
        ticks = ([30, 60, 100, 200, 500, 1000, 2000, 5000, 11000],
                 [100, 150, 200, 250, 300], [1750, 1850, 2000, 2100, 2250])[panel]
        ax.set_xticks(ticks, labels=ticks)
        for i, g in enumerate(groups):
            triangle = edges[i:i+3]
            if triangle[2] < limits[0] or triangle[0] > limits[1]:
                continue
            ax.plot(triangle, [0, 1, 0], color=COLORS[g], lw=1.65 if panel else .85)
            if panel and limits[0] < triangle[1] < limits[1]:
                ax.text(triangle[1], 1.035, str(i), ha="center", color=COLORS[g], weight="bold")
        for cut in CUTS_HZ:
            if limits[0] < cut < limits[1]:
                ax.axvline(cut, ls="--", color=INK, lw=1.25)
        if panel:
            ax.set_title(f"{CUTS_HZ[panel-1]} Hz 附近的通道编号", loc="left", weight="bold")
        else:
            for g, (label, lo, hi) in enumerate(zip("低中高", [30, *CUTS_HZ], [*CUTS_HZ, 11000])):
                ids = np.flatnonzero(groups == g)
                ax.text(np.sqrt(lo*hi), 1.06, f"{label}频   {ids[0]}–{ids[-1]}  ·  {len(ids)} 个",
                        ha="center", color=COLORS[g], weight="bold", fontsize=14)
    fig.text(.05, .045, "三角形表示理论频率响应。相邻滤波器在边界处重叠，按中心频率分组无法完全分离边界两侧的信号。",
             color="#486174", fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    edges, groups = mel_edges_hz(), channel_bands()
    verify(edges, groups)
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    df = pd.DataFrame(dict(channel=np.arange(len(groups)), band=np.array(BANDS)[groups],
                           left_hz=left, center_hz=center, right_hz=right))
    for cut in CUTS_HZ:
        df[f"crosses_{cut}_hz"] = (left < cut) & (right > cut)
    metrics = ROOT / "results/metrics/exp04"
    figures = ROOT / "results/figures/exp04"
    for folder in (metrics, figures):
        folder.mkdir(exist_ok=True, parents=True)
    df.to_csv(metrics / "mel_channels.csv", index=False, float_format="%.9f")
    draw(edges, groups, figures / "mel_bands.png")
    print(df.groupby("band", sort=False).center_hz.agg(["count", "min", "max"]))


if __name__ == "__main__":
    main()
