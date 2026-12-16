"""从项目根目录运行 python -m demo.render；--preview 只生成静帧。"""
import base64
import functools
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from src.common.io import load_spectrogram, load_annotation, load_prediction
from src.dsp.features import log_mel

D = Path(__file__).resolve().parent
WAV = D / "reggae.00051.wav"
VIDEO = D / "BeatThis演示视频.mp4"
TRACK = "gtzan_reggae_00051"
W, H, FPS = 1920, 1080, 60
START, END = 5, 30
COLORS = [(72, 240, 185), (89, 177, 255), (255, 156, 81)]
CENTERS = (352, 960, 1568)
WHITE, MUTED = "#F2F7FF", "#AABBD0"


@functools.lru_cache(None)
def font(size, name):
    file = {"bold":"msyhbd.ttc","plain":"msyh.ttc","latin":"arialbd.ttf",
            "mono":"consolab.ttf"}[name]
    return ImageFont.truetype("C:/Windows/Fonts/"+file,size)


def text(draw,x,y,s,size,color=WHITE,name="bold",anchor="mm"):
    draw.text((x,y),s,font=font(size,name),anchor=anchor,fill=color)


def mix(a,b,t):
    return tuple(int(x+(y-x)*t) for x,y in zip(a,b))


def sprite(color):
    # 三维球面法线、左上角主光、镜面高光与底部反射。
    y,x = np.mgrid[-112:113,-112:113]/49
    r = np.hypot(x,y)
    z = np.sqrt(np.maximum(0,1-r*r))
    diffuse = np.clip(-.45*x-.78*y+.44*z,0,1)
    shine = np.maximum(0,-.31*x-.48*y+.82*z)**55
    rgb = np.array(color)*(.32+.63*diffuse+.43*(1-z)**2+.14*y)[...,None]
    rgb += 210*shine[...,None]+(diffuse**3)[...,None]*57
    rgb = np.where((r>1)[...,None],color,rgb)
    a = np.where(r<1,1,.25*np.exp(-3.6*(r-1)))
    return Image.fromarray(np.clip(np.dstack((rgb,a*255)),0,255).astype("uint8"))


def setup():
    x,sr = sf.read(WAV)
    mel = load_spectrogram(TRACK)
    check = log_mel(x)
    if sr!=22050 or check.shape!=mel.shape or np.mean(abs(check-mel))>.01:
        raise ValueError("音频与实验频谱不匹配")
    streams = [load_annotation(TRACK),load_prediction(TRACK,"final0"),load_prediction(TRACK,"small2")]
    img = Image.new("RGB",(W,H),"#091120")
    g = ImageDraw.Draw(img)
    for j,h in enumerate([18,38,63,32,50,22]):
        g.rounded_rectangle((66+j*12,78-h/2,72+j*12,78+h/2),3,fill=COLORS[0])
    text(g,157,78,"Beat This!",51,WHITE,"latin","lm")
    g.line((434,53,434,103),fill="#42516A",width=2)
    text(g,474,76,"节拍与小节首拍",38,WHITE,"bold","lm")
    text(g,1218,78,"GTZAN   /   REGGAE  051",26,MUTED,"mono")
    text(g,1534,78,"≈ 128 BPM",27,WHITE,"bold")
    g.line((1660,59,1660,99),fill="#42516A",width=2)
    sprites = []
    for x0,c,(title,sub) in zip(CENTERS,COLORS,[("人工标注","REFERENCE"),("主模型","FINAL 0"),("轻量模型","SMALL 2")]):
        g.rounded_rectangle((x0-284,152,x0+284,695),32,fill="#101E31",outline="#27384F",width=2)
        text(g,x0,209,title,38)
        text(g,x0,261,sub,26,c,"mono")
        for k in range(4):
            yy = 326+54*k
            for xx in (x0-198,x0+180):
                g.line((xx,yy,xx+18,yy),fill="#30445B",width=2)
        sprites.append(sprite(c))
    text(g,960,743,"小球落地表示节拍     /     光环扩散表示小节首拍",29,WHITE,"plain")
    text(g,66,827,"波形",25,MUTED,"bold","lm")
    text(g,66,927,"Mel 频谱",25,MUTED,"bold","lm")
    L,R = 222,1848
    segment=x[START*sr:END*sr]
    for u,samples in enumerate(np.array_split(segment,(R-L)//3)):
        amp=max(1,int(36*abs(samples).max()**.7))
        g.line((L+u*3,827-amp,L+u*3,827+amp),fill="#85A5CF",width=2)
    data=mel[START*50:END*50].T[::-1]
    ramp=np.array([[14,25,53],[37,44,102],[64,76,156],[30,154,186],[112,225,219],[255,221,136]])
    v=np.clip(data/np.percentile(data,99.8),0,1)*5
    heat=np.dstack([np.interp(v,np.arange(6),col) for col in ramp.T])
    img.paste(Image.fromarray(heat.astype("uint8")).resize((R-L,116)),(L,870))
    for t in range(START,END+1,5):
        text(g,L+(R-L)*(t-START)/(END-START),1019,f"00:{t:02}",22,MUTED,"mono")
    text(g,66,1017,"原曲时间",22,MUTED,"plain","lm")
    return img,streams,sprites


def frame(t,bg,streams,sprites):
    img=bg.copy()
    g=ImageDraw.Draw(img)
    text(g,1761,78,f"00:{int(t):02}.{int(t*10)%10}",33,WHITE,"mono")
    for cx,c,(beats,downs),ball in zip(CENTERS,COLORS,streams,sprites):
        i = np.searchsorted(beats,t,side="right")-1
        a = beats[i]
        b = beats[i+1] if i+1<len(beats) else a+(a-beats[i-1])
        phase = (t-a)/(b-a)
        lift=4*phase*(1-phase)
        down=downs[np.searchsorted(downs,t,side="right")-1]
        count=i-np.searchsorted(beats,down)+1
        age=t-down
        floor=(16,30,49)
        for k in range(4):
            px = cx+int((k-1.5)*86)
            active = k+1==count
            g.rounded_rectangle((px-35,610,px+35,665),15,fill=c if active else "#1D3047")
            text(g,px,637,str(k+1),30,floor if active else MUTED,"latin")
        for j in range(3):
            f=(age-j*.065)/.37
            if 0<=f<1:
                radius=55+193*(1-(1-f)**2)
                g.ellipse((cx-radius,551-radius*.24,cx+radius,551+radius*.24),
                          outline=mix(floor,c,(1-f)**1.4),width=4-j)
        for j in range(10,0,-1):
            rx=85+j*6
            g.ellipse((cx-rx,551-j-4,cx+rx,551+j+4),
                      fill=mix(floor,c,(1-j/11)*(.22+.62*np.exp(-age*8)+.2*(1-lift))))
        g.line((cx-135,551,cx+135,551),fill=mix(floor,c,.56+.44*(1-lift)),width=3)
        squash=.19*np.exp(-min(t-a,b-t)**2/.0013)
        scale=1+.16*np.exp(-age*9)
        sx,sy=scale*(1+squash),scale*(1-squash)
        w,h=round(225*sx),round(225*sy)
        tile=ball.resize((w,h),Image.Resampling.BILINEAR)
        cy=551-49*sy-179*lift
        img.paste(tile,(cx-w//2,round(cy)-h//2),tile)
    cursor=round(222+1626*(t-START)/(END-START))
    g.line((cursor,790,cursor,991),fill=WHITE,width=4)
    g.polygon([(cursor-10,780),(cursor+10,780),(cursor,794)],fill=WHITE)
    return img


def main():
    assets=setup()
    if "--preview" in sys.argv:
        for i,t in enumerate((5.82,6.01,6.79)):
            frame(t,*assets).resize((960,540)).save(D/f"preview{i}.jpg",quality=94)
        return
    exe=shutil.which("ffmpeg") or str(next((D/".tools/imageio_ffmpeg/binaries").glob("ffmpeg*.exe")))
    cmd=[exe,"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
         "-video_size","1920x1080","-framerate",str(FPS),"-i","pipe:0","-ss",str(START),
         "-t","25","-i",str(WAV),"-af","afade=t=in:d=0.035,afade=t=out:st=24.75:d=0.25",
         "-c:a","aac","-b:a","160k","-ar","44100","-c:v","libx264","-pix_fmt","yuv420p",
         "-preset","veryfast","-crf","16","-movflags","+faststart",str(VIDEO)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for k in range((END-START)*FPS):
            proc.stdin.write(frame(START+k/FPS,*assets).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("编码失败")
    template=(D/"player.template").read_text(encoding="utf8")
    encoded=base64.b64encode(VIDEO.read_bytes()).decode()
    (D/"BeatThis交互演示.html").write_text(template.replace("@VIDEO@",encoded),encoding="utf8")


if __name__=="__main__":
    main()
