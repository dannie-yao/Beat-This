"""仅验证特征实现，未做频段消融。"""
import numpy as np
import pandas as pd
import soxr
import torch
from beat_this.preprocessing import LogMelSpect, load_audio
from src.common.io import ROOT
from src.dsp.features import SR, log_mel


def main():
    path = next((ROOT / "official/tests").glob("*.mp3"))
    audio, sr = load_audio(path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    x = soxr.resample(audio[:30*sr], sr, SR).astype(np.float32)
    t = np.arange(SR, dtype=np.float32)/SR
    reference = LogMelSpect()
    rows = []
    for label, signal in [("silence", t*0), ("440Hz", np.sin(2*np.pi*440*t)),
                          (path.name, x)]:
        ours = log_mel(signal)
        official = reference(torch.as_tensor(signal)).numpy()
        np.testing.assert_allclose(ours, official, atol=1e-3, rtol=0)
        err = abs(ours-official)
        rows.append(dict(source=label, samples=len(signal), frames=len(ours),
                         bins=ours.shape[1], mae=err.mean(), max_abs=err.max()))
    out = ROOT / "results/metrics/exp04"
    out.mkdir(exist_ok=True, parents=True)
    print(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(out/"feature_check.csv", index=False)


if __name__ == "__main__":
    main()
