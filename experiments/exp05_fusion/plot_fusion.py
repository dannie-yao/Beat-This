"""从已生成的 CSV 和事件时间点绘制实验五配图。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from src.common.io import ROOT, FPS, load_spectrogram, load_annotation, load_prediction
from src.dsp.spectral_flux import spectral_flux, onset_peaks
from .run_fusion import OUT, PRED_OUT

FIG = ROOT/"results/figures/exp05"
INK, BLUE, RED, GRAY = "#18324a","#067b84","#c55122","#60788a"
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":12,
                     "text.color":INK,"axes.unicode_minus":False,
                     "xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK})


def draw(title,subtitle,n=2):
    fig,axs = plt.subplots(1,n,figsize=(14,7.875),squeeze=False)
    fig.subplots_adjust(left=.096,right=.955,bottom=.2,top=.73,wspace=.25)
    fig.text(.055,.88,title,fontsize=24,weight="bold")
    fig.text(.055,.81,subtitle,color=GRAY,fontsize=14)
    for ax in axs[0]:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    return fig,axs[0]


def save(fig,name,note):
    fig.text(.055,.052,note,fontsize=11,color=GRAY)
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/f"{name}.png",dpi=180)
    plt.close(fig)


def changes():
    df = pd.read_csv(OUT/"summary.csv")
    fig,axes = draw("两种模型的平均 F1 均在 ±30 ms 时降幅最大",
                    "F1 变化（百分点） = 校正后 − 校正前     /     GTZAN 993 首     /     每类模型 3 组权重")
    for ax,kind,title in zip(axes,["beat","downbeat"],["节拍","小节首拍"]):
        ax.set_title(title,pad=12)
        ax.grid(axis="x",color="#e3edf1")
        ax.axvline(0,color=INK,lw=1)
        for m,offset,c in [("final",.15,BLUE),("small",-.15,RED)]:
            s = df[(df.family==m)&(df.event==kind)].sort_values("ms")
            for i,row in enumerate(s.itertuples()):
                y = 2-i+offset
                ax.plot([row.lo95,row.hi95],[y,y],lw=2,c=c)
                ax.scatter(row.delta_pp,y,color=c,label=m.title() if i==0 else None,s=58,zorder=3)
                ax.text(row.delta_pp,y+.085,f"{row.delta_pp:+.3f}",ha="center",color=c,fontsize=10)
        ax.set(yticks=[2,1,0],yticklabels=["±30 ms","±50 ms","±70 ms"],xlim=(-2,.23),ylim=(-.52,2.58))
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.96,.94),ncol=2,frameon=False)
    save(fig,"f1_delta","圆点为平均变化，横线为逐曲配对重采样 5000 次得到的 95% 区间。零线左侧表示 F1 下降。")


def errors():
    df = pd.read_csv(OUT/"absolute_error_hist.csv")
    fig,axes = draw("校正前后的节拍定位误差分布","仅保留两次均在 ±70 ms 内匹配同一标注的节拍     /     每 5 ms 分箱")
    for ax,m in zip(axes,["final","small"]):
        ax.set_title(m.title(),pad=14)
        ax.grid(axis="y",color="#e3edf1")
        for v,c,label in [("before",BLUE,"校正前"),("after",RED,"校正后")]:
            s = df[(df.family==m)&(df.event=="beat")&(df.version==v)]
            ax.stairs(s.percent.to_numpy(),np.arange(0,71,5),color=c,lw=2.5,label=label)
        ax.set(xlabel="绝对误差（ms）",xlim=(0,70),ylim=(0,df[df.event=="beat"].percent.max()*1.13))
    axes[0].set_ylabel("事件占比（%）")
    axes[1].legend(frameon=False)
    save(fig,"error_distribution","按事件汇总同类三个权重。漏报和误报不进入误差分布，需结合 F1 变化判断整体效果。")


def example():
    t = "gtzan_blues_00000"
    flux = spectral_flux(load_spectrogram(t))
    peaks,base = onset_peaks(flux)
    a,_ = load_prediction(t,"final0")
    with np.load(PRED_OUT/"final0.npz") as z:
        b = z[t+"/beats"]
    refs,_ = load_annotation(t)
    fig,axes = draw("同一首歌中，向通量峰移动也可能偏离标注",
                    "gtzan_blues_00000     /     final0     /     每幅图显示原预测前后 100 ms")
    for ax,center in zip(axes,[6.48,10.8]):
        i = np.argmin(abs(a-center))
        r = refs[np.argmin(abs(refs-a[i]))]
        x = (np.arange(len(flux))/FPS-center)*1000
        vis = abs(x)<101
        ax.plot(x[vis],flux[vis],color=GRAY,marker=".",label="通量")
        ax.plot(x[vis],base[vis],color=GRAY,ls=":",label="门限")
        p = peaks[vis[peaks]]
        ax.scatter(x[p],flux[p],s=60,color=INK,marker="^",label="候选峰")
        for tm,c,label in [(r,INK,"人工标注"),(a[i],BLUE,"原预测"),(b[i],RED,"校正后")]:
            ax.axvline((tm-center)*1000,color=c,ls="--" if tm==r else "-",lw=2,label=label)
        ax.set_title(f"绝对误差  {abs(a[i]-r)*1000:.0f} → {abs(b[i]-r)*1000:.0f} ms",pad=12)
        ax.set(xlim=(-100,100),xlabel=f"相对 {center:.3f} 秒的时间（ms）")
    axes[0].set_ylabel("正向频谱通量")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.02),ncol=6,frameon=False)
    save(fig,"flux_example","")


if __name__ == "__main__":
    changes()
    errors()
    example()
