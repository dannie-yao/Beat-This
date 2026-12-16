"""从项目根目录运行 python -m experiments.exp01_reproduction.run_all。"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_lightning import Callback, Trainer, seed_everything
from torch.utils.data import DataLoader, Subset

from beat_this.dataset.dataset import BeatTrackingDataset
from beat_this.inference import load_checkpoint
from beat_this.model.pl_module import PLBeatThis
from src.model.compat import apply_windows_compat

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official/data"
MODELS = ("final0", "small0", "final1", "small1", "final2", "small2")
SCORES = ["beat_f1", "downbeat_f1"]


class Progress(Callback):
    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if (batch_idx + 1) % 200 == 0:
            print("Processed", batch_idx + 1, flush=True)


def save_csv(frame, path):
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def evaluate(name, loader, ids, device):
    ckpt = load_checkpoint(name)
    hp = ckpt["hyper_parameters"]
    if (hp.get("eval_trim_beats", 5), hp.get("use_dbn", False),
            hp.get("fps", 50), ckpt["datamodule_hyper_parameters"].get("test_dataset")) != (5, False, 50, "gtzan"):
        raise ValueError(f"{name} 评测配置不符合 GTZAN 约定")
    model = PLBeatThis(**hp)
    model.load_state_dict(ckpt["state_dict"])
    del ckpt
    trainer = Trainer(accelerator=device, devices=1, deterministic=True,
                      precision="16-mixed" if device == "gpu" else "32-true",
                      logger=False, enable_checkpointing=False,
                      callbacks=[Progress()], enable_progress_bar=os.isatty(1))
    outputs = trainer.predict(model, loader)
    if len(outputs) != len(ids):
        raise RuntimeError("返回曲目数量异常")
    rows, arrays = [], {}
    for track, (metrics, frames, _, paths) in zip(ids, outputs):
        if Path(paths[0]).parent.name != track:
            raise RuntimeError(f"曲目顺序异常 {track}")
        beats, downbeats = model.postprocessor(frames["beat"][0], frames["downbeat"][0])
        # 每首曲目两个键，保存完整时间序列，单位秒。评分由官方模块裁剪。
        arrays[f"{track}/beats"] = np.asarray(beats, dtype=float)
        arrays[f"{track}/downbeats"] = np.asarray(downbeats, dtype=float)
        rows.append(dict(track_id=track, model=name,
                         beat_f1=float(metrics["F-measure_beat"]),
                         downbeat_f1=float(metrics["F-measure_downbeat"])))
    return pd.DataFrame(rows), arrays


def validate(frame, arrays, name, ids):
    if (frame.track_id.tolist() != ids or not frame.model.eq(name).all()
            or not ((frame[SCORES] >= 0) & (frame[SCORES] <= 1)).all().all()):
        raise ValueError(f"{name} 曲目或 F1 异常")
    for track in ids:
        for kind in ("beats", "downbeats"):
            times = arrays[f"{track}/{kind}"]
            if times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) < 0).any():
                raise ValueError(f"{track} 时间序列异常")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--limit", type=int, help="仅测试前 N 首，输出隔离")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 993:
        parser.error("--limit 必须在 1 到 993 之间")
    os.environ["TORCH_HOME"] = str(ROOT / "weights")
    seed_everything(0, workers=True)
    apply_windows_compat()
    device = "gpu" if torch.cuda.is_available() else "cpu"
    root = ROOT / "results"
    if args.limit:
        root /= f"smoke_{args.limit}"
    if device == "cpu":
        root /= "cpu_fp32"
    metrics, preds = root / "metrics/exp01", root / "predictions/exp01"
    for folder in (metrics, preds):
        folder.mkdir(parents=True, exist_ok=True)
    files = (DATA / "annotations/gtzan/annotations/beats").glob("*.beats")
    ds = BeatTrackingDataset(sorted(f"gtzan/{p.stem}" for p in files), DATA,
                             train_length=None, deterministic=True, augmentations={})
    ids = [item["spect_path"].parent.name for item in ds.items]
    if len(ids) != 993 or len(set(ids)) != 993:
        raise ValueError(f"GTZAN 有效曲目数异常 {len(ids)}")
    ids = ids[:args.limit]
    loader = DataLoader(Subset(ds, range(len(ids))), batch_size=1, num_workers=0)
    save_csv(pd.DataFrame({"track_id": ids}), metrics / "valid_tracks.csv")
    print(device, len(ids), "tracks", flush=True)
    tables = []
    for name in MODELS:
        csv = metrics / f"{name}.csv"
        npz = preds / f"{name}.npz"
        if csv.exists() and npz.exists():
            frame = pd.read_csv(csv, float_precision="round_trip")
            with np.load(npz, allow_pickle=False) as arrays:
                validate(frame, arrays, name, ids)
            print("Verified existing", name, flush=True)
        elif name in args.models:
            print("Evaluating", name, flush=True)
            frame, arrays = evaluate(name, loader, ids, device)
            validate(frame, arrays, name, ids)
            tmp = npz.with_suffix(".tmp.npz")
            np.savez(tmp, **arrays)
            tmp.replace(npz)
            save_csv(frame, csv)
        else:
            continue
        tables.append(frame)
        print(name, frame[SCORES].mean().to_dict(), flush=True)

    if len(tables) == len(MODELS):
        all_rows = pd.concat(tables, ignore_index=True)
        avg = all_rows.groupby("model")[SCORES].mean()
        save_csv(all_rows, metrics / "per_track_metrics.csv")
        save_csv(avg.reset_index(), metrics / "model_metrics.csv")
        summary = []
        for family in ("final", "small"):
            scores = avg.loc[[family + str(i) for i in range(3)]]
            summary.append({"family": family, **scores.mean().add_suffix("_mean"),
                            **scores.std(ddof=0).add_suffix("_std")})
        summary = pd.DataFrame(summary)
        save_csv(summary, metrics / "reproduction_summary.csv")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
