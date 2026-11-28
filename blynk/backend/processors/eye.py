import numpy as np


class EyeStateClassifier:
    def predict_closed(
        self, img: np.ndarray, box: tuple[int, int, int, int], threshold: float = 0.5
    ) -> tuple[bool, float]:
        return False, 0.0
