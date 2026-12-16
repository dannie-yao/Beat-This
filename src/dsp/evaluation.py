"""从 B 的 plot_cases.py 提取的一一匹配算法，输入为已排序的秒数。"""
import numpy as np

TOL = .070
START = 5


def match(reference, prediction):
    """有序序列从左到右匹配最早可用事件，最大化一一匹配数。"""
    hit = np.zeros(len(prediction), dtype=bool)
    i = 0
    for j, t in enumerate(prediction):
        # 直接比较窗口端点，避免恰好 70 ms 时相减舍入。
        while i < len(reference) and reference[i] < t - TOL:
            i += 1
        if i < len(reference) and reference[i] <= t + TOL:
            hit[j] = True
            i += 1
    return hit, 2 * hit.sum() / max(1, len(reference) + len(prediction))


def evaluate_events(reference, prediction):
    ref, pred = (np.asarray(x, dtype=float) for x in (reference, prediction))
    for x in (ref, pred):
        if x.ndim != 1 or not np.isfinite(x).all() or (np.diff(x) < 0).any():
            raise ValueError("时间点必须为有限且有序的一维数组")
    ref, pred = ref[ref >= START], pred[pred >= START]
    hit, f1 = match(ref, pred)
    tp = int(hit.sum())
    return dict(tp=tp, fp=len(pred)-tp, fn=len(ref)-tp, f1=float(f1),
                precision=tp/max(1, len(pred)), recall=tp/max(1, len(ref)))
