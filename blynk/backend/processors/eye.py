import logging
import random
from functools import lru_cache
from threading import Lock
from typing import Any

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageEnhance

from .blink_types import Box, EyeSample

LOGGER = logging.getLogger(__name__)

EYE_LOCK = Lock()
EYE_KEYPOINT_INDICES = (0, 1)
EYE_WINDOW_WIDTH_RATIO = 0.25
EYE_WINDOW_HEIGHT_RATIO = 0.2
EYE_PATCH_PAD = 0.2
MIN_WINDOW_SIZE = 100
PATCH_HUE_SHIFT = 180
PATCH_CONTRAST_RANGE = (0.9, 1.1)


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


@lru_cache(maxsize=1)
def get_eye_classifier() -> EyeStateClassifier:
    LOGGER.debug("Creating eye state classifier")
    return EyeStateClassifier()


def eye_windows(detection: Any, image_size: tuple[int, int]) -> list[Box]:
    keypoints = detection.keypoints or []
    if len(keypoints) <= max(EYE_KEYPOINT_INDICES):
        return []

    width, height = image_size
    box = detection.bounding_box
    half_width = box.width * EYE_WINDOW_WIDTH_RATIO / 2
    half_height = box.height * EYE_WINDOW_HEIGHT_RATIO / 2

    windows: list[Box] = []
    for index in EYE_KEYPOINT_INDICES:
        keypoint = keypoints[index]
        centre_x = keypoint.x * width
        centre_y = keypoint.y * height
        windows.append(
            (
                int(centre_x - half_width),
                int(centre_y - half_height),
                int(centre_x + half_width),
                int(centre_y + half_height),
            )
        )
    return windows


def padded_window(window: Box, image_size: tuple[int, int]) -> Box:
    x1, y1, x2, y2 = window
    width, height = image_size
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    pad_x = int((x2 - x1) * EYE_PATCH_PAD)
    pad_y = int((y2 - y1) * EYE_PATCH_PAD)
    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)
    right = min(width, x2 + pad_x)
    bottom = min(height, y2 + pad_y)

    patch_width = min(width, max(right - left, MIN_WINDOW_SIZE))
    patch_height = min(height, max(bottom - top, MIN_WINDOW_SIZE))
    if patch_width != right - left or patch_height != bottom - top:
        centre_x = (left + right) / 2
        centre_y = (top + bottom) / 2
        left = round(centre_x - patch_width / 2)
        top = round(centre_y - patch_height / 2)
        left = max(0, min(left, width - patch_width))
        top = max(0, min(top, height - patch_height))
        right = left + patch_width
        bottom = top + patch_height

    return left, top, right, bottom


def analyse_eyes(
    image: Image.Image,
    detections: list[Any],
    face_ids: list[int],
    image_index: int,
) -> tuple[int, float, list[EyeSample]]:
    if not detections:
        return 0, 0.0, []

    bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    classifier = get_eye_classifier()

    blink_count = 0
    blink_score = 0.0
    samples: list[EyeSample] = []
    with EYE_LOCK:
        for detection_index, detection in enumerate(detections):
            windows = eye_windows(detection, image.size)
            detection_closed = False
            detection_score = 0.0
            for eye_index, window in enumerate(windows):
                closed, probability = classifier.predict_closed(bgr, window)
                padded = padded_window(window, image.size)
                patch = image.crop(padded)
                samples.append(
                    {
                        "face_id": face_ids[detection_index],
                        "eye_index": eye_index,
                        "image_index": image_index,
                        "window": padded,
                        "patch": patch,
                        "closed": closed,
                        "probability": probability,
                    }
                )
                detection_closed = detection_closed or closed
                if closed:
                    detection_score += probability
                LOGGER.debug(
                    "Eye window=%s closed=%s probability=%.4f",
                    window,
                    closed,
                    probability,
                )
            if detection_closed:
                blink_count += 1
                blink_score += detection_score
    return blink_count, blink_score, samples


def eye_is_closed(
    samples: list[EyeSample],
    base_index: int,
    face_id: int,
    eye_index: int,
) -> bool:
    return any(
        sample["image_index"] == base_index
        and sample["face_id"] == face_id
        and sample["eye_index"] == eye_index
        and sample["closed"]
        for sample in samples
    )


def closed_eye_samples(
    samples: list[EyeSample],
    base_index: int,
    face_id: int,
    eye_index: int,
) -> list[EyeSample]:
    return [
        sample
        for sample in samples
        if sample["image_index"] != base_index
        and sample["face_id"] == face_id
        and sample["eye_index"] == eye_index
        and sample["closed"]
    ]


def most_different_patch(
    image: Image.Image,
    target: Box,
    candidates: list[EyeSample],
) -> tuple[EyeSample, Image.Image, float] | None:
    left, top, right, bottom = target
    size = (right - left, bottom - top)
    target_pixels = np.asarray(image.crop(target).convert("RGB"), dtype=np.int16)
    best_sample: EyeSample | None = None
    best_patch: Image.Image | None = None
    best_difference = -1.0

    for sample in candidates:
        patch = sample["patch"].convert("RGB").resize(size, Image.Resampling.BILINEAR)
        difference = float(
            np.abs(target_pixels - np.asarray(patch, dtype=np.int16)).mean()
        )
        if difference > best_difference:
            best_sample, best_patch, best_difference = sample, patch, difference

    if best_sample is None or best_patch is None:
        return None
    return best_sample, best_patch, best_difference


def transform_patch(patch: Image.Image, *, apply_hue_shift: bool = True) -> Image.Image:
    if not apply_hue_shift:
        return patch
    hue_shift = random.randint(-PATCH_HUE_SHIFT, PATCH_HUE_SHIFT)
    hue, saturation, value = patch.convert("HSV").split()
    hue = hue.point(lambda channel: (channel + hue_shift) % 256)
    shifted = Image.merge("HSV", (hue, saturation, value)).convert("RGB")
    contrast = random.uniform(*PATCH_CONTRAST_RANGE)
    return ImageEnhance.Contrast(shifted).enhance(contrast)


def patch_open_eyes(
    image: Image.Image,
    samples: list[EyeSample],
    detections: list[Any],
    face_ids: list[int],
    base_index: int,
    *,
    apply_hue_shift: bool = True,
) -> int:
    patched = 0
    for detection_index, detection in enumerate(detections):
        face_id = face_ids[detection_index]
        for eye_index, window in enumerate(eye_windows(detection, image.size)):
            if eye_is_closed(samples, base_index, face_id, eye_index):
                continue

            candidates = closed_eye_samples(samples, base_index, face_id, eye_index)
            if not candidates:
                continue

            target = padded_window(window, image.size)
            best = most_different_patch(image, target, candidates)
            if best is None:
                continue

            sample, patch, difference = best
            left, top, _, _ = target
            image.paste(
                transform_patch(patch, apply_hue_shift=apply_hue_shift), (left, top)
            )
            patched += 1
            LOGGER.debug(
                "Patched face_id=%s eye=%d from frame=%d diff=%.2f",
                face_id,
                eye_index,
                sample["image_index"],
                difference,
            )
    return patched
