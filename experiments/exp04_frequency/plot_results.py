"""从第四阶段的两张统计表生成实验四答辩用图，无需权重和音频。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.common.io import ROOT

DATA = ROOT / "results/metrics/exp04"
OUT = ROOT / "results/figures/exp04"
INK, MUTED, BLUE, ORANGE = "#152c44", "#486174", "#136b87", "#c45320"
LABELS = ["完整频谱", "仅低频", "仅中频", "仅高频", "去低频", "去中频", "去高频"]
EVENTS = {"beat": "节拍", "downbeat": "小节首拍"}
FAMILIES = {"final": BLUE, "small": ORANGE}
REMOVALS = ["G4", "G5", "G6"]


def canvas(title, subtitle, note):
    fig = plt.figure(figsize=(16, 9))
    fig.text(.05, .905, title, weight="bold", fontsize=24)
    fig.text(.05, .836, subtitle, color=MUTED, fontsize=14)
    fig.text(.05, .05, note, color=MUTED, fontsize=12)
    return fig


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=160)
    plt.close(fig)


def performance(scores):
    fig = canvas("单独保留一个频段时，节拍得分在高频最高，首拍得分在中频最高",
                 "GTZAN  ·  993 首曲目    /    每组权重先对曲目取平均，再对三组权重取平均",
                 "柱长表示平均 F1，横线表示三组权重的均值 ± 1 个总体标准差。所有条件均沿用实验一的 ±70 毫秒匹配规则。")
    fig.legend(handles=[Patch(color=c, label=f.title()) for f,c in FAMILIES.items()],
               loc="upper right", bbox_to_anchor=(.96,.882), ncol=2, frameon=False)
    groups = [f"G{i}" for i in range(7)]
    y = np.arange(7) + np.array([0, .32, .32, .32, .64, .64, .64])
    for j, (event, label) in enumerate(EVENTS.items()):
        ax = fig.add_axes([.15+.433*j, .16, .386, .578])
        ax.set_title(label+" F1（%）", weight="bold", pad=14)
        ax.set(xlim=(0, 111), ylim=(8.15, -.5), xticks=range(0,101,20))
        ax.set_yticks(y, labels=[f"{g}    {s}" for g,s in zip(groups,LABELS)] if not j else [])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1eaef")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        for h in (.66, 3.98):
            ax.axhline(h, color="#cbd8df")
        for offset, (family,color) in zip((-.19,.19), FAMILIES.items()):
            data = scores.xs(family, level="family").loc[groups]*100
            mean, sd = data[event+"_f1_mean"], data[event+"_f1_std"]
            ax.barh(y+offset, mean, height=.305, color=color, xerr=sd,
                    error_kw=dict(ecolor=INK, capsize=3, lw=1.4))
            for pos, v, err in zip(y+offset, mean, sd):
                ax.text(v+err+1.6, pos, f"{v:.2f}", va="center", fontsize=11)
    save(fig, "f1_comparison")


def heatmap(drops):
    fig = canvas("去除中频后，两种模型的首拍 F1 都下降约 20 个百分点",
                 "相对完整频谱的平均 F1 下降量（百分点）    /    数值越大，模型对该频段缺失越敏感",
                 "三段各含 6、58、64 个 Mel 通道。相邻滤波器有重叠，遮蔽结果同时受频带位置和遮蔽范围影响。")
    ax = fig.add_axes([.202, .20, .663, .525])
    values = np.array([[drops.loc[(g,f,e), "mean_pp"] for e in EVENTS for f in FAMILIES]
                       for g in REMOVALS])
    cmap = LinearSegmentedColormap.from_list("drop", ["#f3f8fa","#b5dde0","#287c8b","#102e49"])
    img = ax.imshow(values, cmap=cmap, vmin=0, vmax=22, aspect="auto")
    ax.set_yticks(range(3), labels=["去低频\n30–200 Hz","去中频\n200–2,000 Hz","去高频\n2,000–11,000 Hz"])
    ax.set_xticks(range(4), labels=["节拍 · Final","节拍 · Small","首拍 · Final","首拍 · Small"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=14, labelsize=14)
    ax.spines[:].set_visible(False)
    for i in range(3):
        for j in range(4):
            v = values[i,j]
            ax.text(j,i,f"{v:.2f}", ha="center", va="center", fontsize=25,
                    color="white" if v>12 else INK, weight="bold")
    for x in (.5,1.5,2.5):
        ax.axvline(x, color="white", lw=9 if x==1.5 else 3)
    for y in (.5,1.5):
        ax.axhline(y, color="white", lw=3)
    cb = fig.colorbar(img, cax=fig.add_axes([.893,.20,.015,.525]), ticks=[0,5,10,15,20,22])
    cb.outline.set_visible(False)
    save(fig,"sensitivity_heatmap")


def differences(gaps):
    fig = canvas("轻量模型的平均降幅更大，六项比较中有五项区间未跨零",
                 "Small 的 F1 降幅 − Final 的 F1 降幅（百分点）    /    正值表示 Small 损失更多",
                 "按 993 首曲目配对重采样 5,000 次。区间反映曲目抽样波动，未校正多重比较。")
    ax = fig.add_axes([.22,.20,.465,.535])
    ax.set(xlim=(-.5,3.1),ylim=(-.55,5.55),xlabel="额外下降量（百分点）")
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e1eaef")
    ax.tick_params(length=0, pad=9)
    ax.axvline(0, color=INK, lw=1.6)
    for y in [1.5,3.5]:
        ax.axhline(y,color="#d9e3e8")
    fig.text(.74,.76,"平均差值",ha="center",weight="bold")
    fig.text(.872,.76,"95% 置信区间",ha="center",weight="bold")
    labels = []
    for i, g in enumerate(REMOVALS):
        for j,(event,label) in enumerate(EVENTS.items()):
            y = 5 - 2*i - j
            labels.append(f"{LABELS[i+4]}    ·    {label}")
            row = gaps.loc[g,event]
            v,lo,hi = row.mean_pp, row.ci95_low_pp, row.ci95_high_pp
            color = (BLUE,ORANGE)[j]
            ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt="o",ms=10,lw=2.3,capsize=6,color=color)
            for x, s in [(1.118,f"{v:+.2f}"), (1.402,f"[{lo:.2f},  {hi:.2f}]")]:
                ax.text(x,y,s,transform=ax.get_yaxis_transform(),ha="center",va="center",
                        color=color if x<1.2 else INK, fontsize=14)
    ax.set_yticks(range(5,-1,-1), labels=labels)
    save(fig,"model_gap_ci")


def main():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"], "font.size":13,
                         "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
                         "axes.unicode_minus":False})
    scores = pd.read_csv(DATA/"group_summary.csv").set_index(["group","family"],verify_integrity=True)
    effects = pd.read_csv(DATA/"paired_effects.csv")
    drops = effects[effects.metric=="drop"].set_index(["group","family","event"],verify_integrity=True)
    gaps = effects[effects.metric=="model_gap"].set_index(["group","event"],verify_integrity=True)
    for g in REMOVALS:
        for e in EVENTS:
            means = scores[e+"_f1_mean"].unstack()
            loss = 100*(means.loc["G0"]-means.loc[g])
            for f in FAMILIES:
                np.testing.assert_allclose(loss[f], drops.at[(g,f,e),"mean_pp"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(loss.small-loss.final,gaps.at[(g,e),"mean_pp"],atol=1e-10,rtol=0)
    OUT.mkdir(parents=True,exist_ok=True)
    performance(scores)
    heatmap(drops)
    differences(gaps)


if __name__ == "__main__":
    main()
