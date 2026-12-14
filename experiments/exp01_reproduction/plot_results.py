"""从实验一和实验三的 CSV 生成答辩用图。论文基准取自 arXiv:2407.21658 Table 2。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "figures"

INK, BLUE, ORANGE = "#152c44", "#136b87", "#c45320"
plt.rcParams.update({"font.family":["Microsoft YaHei", "DejaVu Sans"],
                     "text.color":INK, "xtick.color":INK, "ytick.color":INK,
                     "font.size":12, "axes.unicode_minus":False})


def canvas(title, sub, n):
    fig, axes = plt.subplots(1, n, figsize=(14, 7.875))
    fig.subplots_adjust(left=.07, right=.97, top=.74, bottom=.19, wspace=.30)
    fig.text(.055,.88,title,fontsize=24,weight="bold")
    fig.text(.055,.81,sub,fontsize=14,color="#486174")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e2eaf0")
        ax.tick_params(length=0,pad=8)
    return fig, axes


def save(fig, name, note):
    fig.text(.055,.055,note,fontsize=11,color="#486174")
    path = OUT / (name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def scores():
    df = pd.read_csv(ROOT/"metrics/exp01/reproduction_summary.csv").set_index("family").loc[["final","small"]]*100
    fig, axes = canvas("GTZAN 复现结果与论文对照", "993 首曲目   /   每种模型 3 组权重   /   F1 均值与标准差（%）",2)
    for ax,key,title,ref in zip(axes,["beat","downbeat"],["节拍 Beat","小节首拍 Downbeat"],
                              [[(89.1,.3),(88.8,.2)],[(78.3,.4),(77.2,.2)]]):
        ax.set_title(title,fontsize=16,pad=15)
        ax.set_ylim(0,105)
        ax.set_xticks([0,1],["Final","Small"])
        for i,(label,color) in enumerate([("论文","#a9becb"),("复现",BLUE)]):
            y,sd = np.array(ref).T if not i else (df[key+"_f1_mean"],df[key+"_f1_std"])
            x=np.arange(2)+(i-.5)*.39
            ax.bar(x,y,.36,color=color,yerr=sd,capsize=5,ecolor=INK,label=label)
            for xx,v,s in zip(x,y,sd):
                text=f"{v:.2f} ± {s:.2f}" if i else f"{v:.1f} ± {s:.1f}"
                ax.text(xx,v+3,text,ha="center",fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.965,.93),ncol=2,frameon=False)
    save(fig,"exp01/reproduction","来源  Beat This! 论文 Table 2 与本次实测   |   误差棒表示三组权重的总体标准差，按论文精度保留一位小数后四项结果一致。")


def cost():
    df=pd.read_csv(ROOT/"metrics/exp03/benchmark_summary.csv").set_index("family").loc[["final","small"]]
    raw=pd.read_csv(ROOT/"metrics/exp03/benchmark_raw.csv")
    fig,axes=canvas("轻量化对模型大小和推理耗时的影响","RTX 4060 Laptop GPU   /   同一段 30 秒频谱   /   每组预热 5 次，计时 10 次",4)
    for ax,key,title in zip(axes,["params","file_mb","peak_mib","mean_ms"],
                            ["参数量（百万）","权重文件（MB）","峰值显存（MiB）","推理时间（ms）"]):
        ax.set_title(title,pad=14,fontsize=14)
        ax.set_xticks([0,1],["Final","Small"])
        ax.set_xlim(-.56,1.56)
        values=df[key].to_numpy()/(1e6 if key=="params" else 1)
        top=raw.ms.max() if key=="mean_ms" else max(values)
        ax.set_ylim(0,top*1.19)
        for i,(family,c) in enumerate([("final",BLUE),("small",ORANGE)]):
            v=values[i]
            if key=="mean_ms":
                points=raw.loc[raw.family==family,"ms"]
                ax.scatter(i+np.linspace(-.19,.19,len(points)),points,s=18,color=c,alpha=.7)
                ax.hlines(v,i-.31,i+.31,color=INK,lw=2.5)
                y=top*1.055
            else:
                ax.bar(i,v,.57,color=c)
                y=v
            ax.text(i,y+.04*top,f"{v:.2f}",ha="center",weight="bold")
    save(fig,"exp03/benchmark","散点为单次计时，横线为均值。计时包含模型前向和后处理，排除文件读取、权重加载和输入传输。显存为 PyTorch 分配峰值。")


if __name__ == "__main__":
    scores()
    cost()
