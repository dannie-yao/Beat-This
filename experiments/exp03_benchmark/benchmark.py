"""实验三。固定同一段 GPU 上的 30 秒频谱，每组预热 5 次、计时 10 次。"""
import gc
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from beat_this.inference import Spect2Frames
from beat_this.model.postprocessor import Postprocessor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/metrics/exp03"
TRACK = "gtzan_blues_00000"
ORDER = ("final0", "small0", "small1", "final1", "final2", "small2")


@torch.inference_mode()
def measure(name, spect):
    ckpt = ROOT / f"weights/hub/checkpoints/beat_this-{name}.ckpt"
    predictor = Spect2Frames(str(ckpt), device="cuda", float16=True)
    post = Postprocessor(type="minimal", fps=50)

    def predict():
        return post(*predictor(spect))

    for _ in range(5):
        reference = predict()
    assert len(reference[0]) and np.isin(reference[1], reference[0]).all()
    rows = []
    for i in range(10):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        events = predict()
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        for a, b in zip(reference, events):
            np.testing.assert_array_equal(a, b)
        rows.append(dict(model=name, family=name[:-1], trial=i+1, ms=elapsed,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20,
                         params=sum(p.numel() for p in predictor.model.parameters()),
                         file_mb=ckpt.stat().st_size/1e6, beats=len(events[0]),
                         downbeats=len(events[1])))
    return rows


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("本实验须使用 CUDA")
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "official/data/audio/spectrograms/gtzan.npz") as bundle:
        spect = torch.tensor(bundle[f"{TRACK}/track"][:1500], device="cuda",
                             dtype=torch.float32)
    assert spect.shape == (1500, 128)
    info = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cuda=torch.version.cuda, track=TRACK, frames=[0, 1500], fps=50,
                precision="CUDA AMP FP16", warmup=5, trials=10, order=ORDER,
                scope="GPU-resident spectrogram to CPU events, minimal postprocessing")
    rows = []
    for name in ORDER:
        gc.collect()
        torch.cuda.empty_cache()
        rows.extend(measure(name, spect))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark_raw.csv", index=False)
    (OUT / "benchmark_config.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    for key, filename in (("model", "benchmark_models"), ("family", "benchmark_summary")):
        summary = df.groupby(key).agg(
            trials=("ms","size"), mean_ms=("ms","mean"),
            std_ms=("ms",lambda x: x.std(ddof=0)), median_ms=("ms","median"),
            peak_mib=("peak_mib","max"), params=("params","first"),
            file_mb=("file_mb","mean"))
        summary["rtf"] = summary.mean_ms / 30000
        summary.to_csv(OUT / (filename + ".csv"))
        print(summary.to_string())


if __name__ == "__main__":
    main()
