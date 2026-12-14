"""
实验一：Beat This 单曲推理与评价验证

主要功能：
1. 读取 GTZAN 官方频谱和人工标注
2. 加载指定的预训练模型
3. 执行单曲推理
4. 使用官方评价方法计算 Beat F1 和 Downbeat F1
5. 导出 JSON 结果，供同学 B 独立核验
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from beat_this.dataset.dataset import BeatTrackingDataset
from beat_this.inference import load_checkpoint
from beat_this.model.pl_module import PLBeatThis

from src.model.compat import apply_windows_compat


# ============================================================
# 1. 项目路径及实验配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "official" / "data"

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "predictions" / "exp01" / "single"
)

MODEL_NAMES = (
    "final0",
    "final1",
    "final2",
    "small0",
    "small1",
    "small2",
)


# ============================================================
# 2. 加载单首音乐的数据
# ============================================================

def load_single_track(track_id):
    """读取指定曲目的官方频谱和人工标注。"""

    dataset = BeatTrackingDataset(
        item_names=[f"gtzan/{track_id}"],
        data_folder=DATA_DIR,
        spect_fps=50,
        train_length=None,
        deterministic=True,
        augmentations={},
    )

    if len(dataset) != 1:
        raise ValueError(
            f"曲目 {track_id} 无法加载，请检查数据及首拍标注。"
        )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    return batch


# ============================================================
# 3. 加载预训练模型
# ============================================================

def load_beat_model(model_name, device):
    """按照官方评测脚本的方式构建模型。"""

    print(f"\n正在加载模型：{model_name}")

    checkpoint = load_checkpoint(model_name)

    hparams = checkpoint["hyper_parameters"]

    # 检查评测设置
    trim_seconds = hparams.get("eval_trim_beats", 5)
    use_dbn = hparams.get("use_dbn", False)
    fps = hparams.get("fps", 50)

    print(f"开头裁剪时间：{trim_seconds} 秒")
    print(f"使用 DBN：{use_dbn}")
    print(f"频谱帧率：{fps} FPS")

    if use_dbn or trim_seconds != 5 or fps != 50:
        raise ValueError("模型配置与本次实验约定不一致，请检查权重。")

    model = PLBeatThis(**hparams)

    model.load_state_dict(checkpoint["state_dict"])

    model = model.to(device)
    model.eval()

    parameter_count = sum(
        p.numel() for p in model.model.parameters()
    )

    print(f"运行设备：{device}")
    print(f"模型参数量：{parameter_count:,}")

    return model


# ============================================================
# 4. 执行模型推理及官方评价
# ============================================================

def run_inference(model, batch, device):
    """运行官方单曲预测流程。"""

    batch["spect"] = batch["spect"].to(
        device=device,
        dtype=torch.float32,
    )

    batch["padding_mask"] = batch["padding_mask"].to(device)

    with torch.inference_mode():

        # 使用官方 predict_step 获取逐曲指标和帧级预测
        metrics, predictions, _, _ = model.predict_step(
            batch,
            batch_idx=0,
        )

        # 将帧级输出转换成节拍和首拍时间点
        beats, downbeats = model.postprocessor(
            predictions["beat"][0],
            predictions["downbeat"][0],
        )

    return (
        np.asarray(beats, dtype=np.float64),
        np.asarray(downbeats, dtype=np.float64),
        metrics,
    )


# ============================================================
# 5. 获取人工标注
# ============================================================

def get_reference(batch):
    """读取官方保存的原始时间标注，单位为秒。"""

    reference_beats = np.frombuffer(
        batch["truth_orig_beat"][0],
        dtype=np.float64,
    )

    reference_downbeats = np.frombuffer(
        batch["truth_orig_downbeat"][0],
        dtype=np.float64,
    )

    return reference_beats, reference_downbeats


# ============================================================
# 6. 保存单曲结果
# ============================================================

def save_results(
    track_id,
    model_name,
    beats,
    downbeats,
    reference_beats,
    reference_downbeats,
    metrics,
):
    """保存完整预测时间、真实时间和官方 F1。"""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / f"{track_id}_{model_name}.json"

    result = {
        "track_id": track_id,
        "model": model_name,
        "time_unit": "seconds",
        "fps": 50,
        "eval_trim_seconds": 5,
        "tolerance_seconds": 0.07,
        "use_dbn": False,

        "beats": beats.tolist(),
        "downbeats": downbeats.tolist(),

        "reference_beats": reference_beats.tolist(),
        "reference_downbeats": reference_downbeats.tolist(),

        "beat_f1": float(metrics["F-measure_beat"]),
        "downbeat_f1": float(metrics["F-measure_downbeat"]),
    }

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    print(f"\n结果已保存至：{output_file}")


# ============================================================
# 7. 主程序
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Beat This 单曲推理测试"
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=MODEL_NAMES,
        default="final0",
        help="预训练模型名称",
    )

    parser.add_argument(
        "--track",
        type=str,
        default="gtzan_blues_00000",
        help="GTZAN 曲目编号",
    )

    args = parser.parse_args()

    # 启用 Windows 路径兼容处理
    apply_windows_compat()

    # 自动选择运行设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("Beat This 单曲推理测试")
    print("=" * 60)

    print(f"曲目编号：{args.track}")
    print(f"模型名称：{args.model}")
    print(f"运行设备：{device}")

    # 加载数据
    batch = load_single_track(args.track)

    print(f"输入频谱维度：{tuple(batch['spect'].shape)}")

    # 读取人工标注
    reference_beats, reference_downbeats = get_reference(batch)

    # 加载模型
    model = load_beat_model(args.model, device)

    # 执行推理
    beats, downbeats, metrics = run_inference(
        model,
        batch,
        device,
    )

    # 打印结果
    print("\n" + "=" * 60)
    print("单曲预测结果")
    print("=" * 60)

    print(f"真实节拍数量：{len(reference_beats)}")
    print(f"预测节拍数量：{len(beats)}")

    print(f"真实首拍数量：{len(reference_downbeats)}")
    print(f"预测首拍数量：{len(downbeats)}")

    print("\n前 10 个真实节拍：")
    print(np.round(reference_beats[:10], 4))

    print("\n前 10 个预测节拍：")
    print(np.round(beats[:10], 4))

    print("\n前 10 个真实首拍：")
    print(np.round(reference_downbeats[:10], 4))

    print("\n前 10 个预测首拍：")
    print(np.round(downbeats[:10], 4))

    beat_f1 = float(metrics["F-measure_beat"])
    downbeat_f1 = float(metrics["F-measure_downbeat"])

    print("\n" + "=" * 60)
    print("官方评价指标")
    print("=" * 60)

    print(f"Beat F1：{beat_f1:.6f} ({beat_f1:.2%})")
    print(f"Downbeat F1：{downbeat_f1:.6f} ({downbeat_f1:.2%})")

    # 保存预测与标注
    save_results(
        args.track,
        args.model,
        beats,
        downbeats,
        reference_beats,
        reference_downbeats,
        metrics,
    )

    print("\n单曲测试完成！")


if __name__ == "__main__":
    main()