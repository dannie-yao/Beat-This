"""NumPy 实现官方参数下的 STFT、Slaney 三角滤波器组与对数幅度谱。"""
import numpy as np

SR, NFFT, HOP = 22050, 1024, 441


def stft(signal):
    """单声道 22050 Hz，输出 (帧数, 513) 单边复频谱。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or len(x) <= NFFT//2 or not np.isfinite(x).all():
        raise ValueError("需要长度超过 512 的有限单声道信号")
    padded = np.pad(x, NFFT//2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, NFFT)[::HOP]
    window = np.hanning(NFFT+1)[:-1]
    return np.fft.rfft(frames*window, norm="ortho")


def mel_edges_hz():
    """128 个中心加左右边界。Slaney 标度在 1 kHz 以下线性、以上对数。"""
    step = np.log(6.4)/27
    mel = np.linspace(30*0.015, 15 + np.log(11000/1000)/step, 130)
    return np.where(mel < 15, mel/0.015, 1000*np.exp((mel-15)*step))


def mel_filters():
    freqs = np.fft.rfftfreq(NFFT, 1/SR)[:, None]
    edges = mel_edges_hz()
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    return np.maximum(0, np.minimum((freqs-left)/(center-left),
                                    (right-freqs)/(right-center)))


def log_mel(signal):
    return np.log1p(1000 * (np.abs(stft(signal)) @ mel_filters())).astype(np.float32)
