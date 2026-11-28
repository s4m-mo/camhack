import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


class EyeStateClassifier:
    def __init__(self):
        self.interpreter = Interpreter(model_path="models/eye-sm-v2-8e.tflite")
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict_closed(
        self, img: np.ndarray, box: tuple[int, int, int, int], threshold: float = 0.25
    ) -> tuple[bool, float]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("img must be a three-channel BGR image")

        left, top, right, bottom = box
        height, width = img.shape[:2]
        left, right = max(0, left), min(width, right)
        top, bottom = max(0, top), min(height, bottom)
        if left >= right or top >= bottom:
            raise ValueError(f"box does not overlap the image: {box}")

        input_details = self.input_details[0]
        _, input_height, input_width, _ = input_details["shape"]
        eye_bgr = img[top:bottom, left:right]
        eye_rgb = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2RGB)
        eye_rgb = cv2.resize(eye_rgb, (input_width, input_height))
        input_tensor = np.expand_dims(eye_rgb, axis=0).astype(np.float32)

        self.interpreter.set_tensor(input_details["index"], input_tensor)
        self.interpreter.invoke()

        output_details = self.output_details[0]
        logits = self.interpreter.get_tensor(output_details["index"]).reshape(-1)
        if logits.size != 2:
            raise ValueError(f"expected two model output scores, got {logits.size}")

        exp_scores = np.exp(logits - np.max(logits))
        closed_probability = float(exp_scores[0] / exp_scores.sum())
        return closed_probability >= threshold, closed_probability
