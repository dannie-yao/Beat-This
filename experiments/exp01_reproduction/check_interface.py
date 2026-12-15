"""抽查统一接口返回的完整时间点，需六组权重和实验一预测文件。"""
import numpy as np
from src.common.io import MODELS, load_spectrogram, load_prediction
from src.model.inference import BeatPredictor


def main():
    tracks = ("gtzan_blues_00000", "gtzan_reggae_00051", "gtzan_reggae_00002")
    for name in MODELS:
        predictor = BeatPredictor(name, device="cuda")
        for track in tracks:
            actual = predictor.predict_spectrogram(load_spectrogram(track))
            expected = load_prediction(track, name)
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
        print(name, "OK")


if __name__ == "__main__":
    main()
