"""复用官方分段与 minimal 后处理。每组权重只需初始化一次。"""
import numpy as np
import torch
from beat_this.inference import Spect2Frames
from beat_this.model.postprocessor import Postprocessor
from src.common.io import ROOT, MODELS, FPS


class BeatPredictor:
    def __init__(self, model_name="final0", device=None):
        if model_name not in MODELS:
            raise ValueError(model_name)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = ROOT / f"weights/hub/checkpoints/beat_this-{model_name}.ckpt"
        self.frames = Spect2Frames(str(path) if path.exists() else model_name,
                                   self.device, float16=self.device.type == "cuda")
        self.post = Postprocessor(type="minimal", fps=FPS)

    @torch.inference_mode()
    def predict_spectrogram(self, spectrogram):
        """输入整曲 log-Mel，输出未裁剪的节拍及首拍秒数。"""
        x = np.asarray(spectrogram, dtype=np.float32, order="C")
        if x.ndim != 2 or x.shape[1] != 128 or not len(x) or not np.isfinite(x).all():
            raise ValueError("需要非空、有限的 (T, 128) log-Mel")
        return self.post(*self.frames(torch.as_tensor(x, device=self.device)))
