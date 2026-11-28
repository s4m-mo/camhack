import logging
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import tqdm
from PIL import Image, ImageDraw

from .eye import EyeStateClassifier

Centre = tuple[float, float]
FaceCentre = tuple[int, Centre, Centre]
FaceCentres = dict[int, list[FaceCentre]]
FaceIds = dict[int, list[int]]
EyeSample = dict[str, Any]
Box = tuple[int, int, int, int]

MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "blaze_face_full_range.tflite"
)
DETECTOR_LOCK = Lock()
EYE_LOCK = Lock()
MATCH_DISTANCE = 0.25
EYE_KEYPOINT_INDICES = (0, 1)
EYE_WINDOW_WIDTH_RATIO = 0.25
EYE_WINDOW_HEIGHT_RATIO = 0.2
EYE_PATCH_DIR = Path(__file__).resolve().parent.parent / "logging" / "eye_patches"
EYE_PATCH_PAD = 0.2
MIN_WINDOW_SIZE = 100
BLINK_COLOUR = "blue"
NO_BLINK_COLOUR = "yellow"
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_detector():
    LOGGER.debug("Creating face detector from %s", MODEL_PATH)
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.25,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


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
        left = int(round(centre_x - patch_width / 2))
        top = int(round(centre_y - patch_height / 2))
        left = max(0, min(left, width - patch_width))
        top = max(0, min(top, height - patch_height))
        right = left + patch_width
        bottom = top + patch_height

    return left, top, right, bottom


def save_eye_patch(
    image: Image.Image,
    window: Box,
    image_index: int,
    detection_index: int,
    eye_index: int,
    closed: bool,
    probability: float,
) -> tuple[Image.Image, Box]:
    padded = padded_window(window, image.size)

    EYE_PATCH_DIR.mkdir(parents=True, exist_ok=True)
    path = EYE_PATCH_DIR / (
        f"frame{image_index:03d}_face{detection_index:02d}_eye{eye_index}"
        f"_{'closed' if closed else 'open'}_{probability:.3f}.png"
    )
    patch = image.crop(padded)
    patch.save(path)
    LOGGER.debug("Saved eye patch %s", path)
    return patch, padded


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
                patch, padded = save_eye_patch(
                    image,
                    window,
                    image_index,
                    detection_index,
                    eye_index,
                    closed,
                    probability,
                )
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


def detect_faces(image: Image.Image) -> list[Any]:
    rgb = image.convert("RGB")
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.array(rgb),
    )
    with DETECTOR_LOCK:
        detections = list(get_detector().detect(mp_image).detections)
    LOGGER.debug("Detected %d face(s) in image %s", len(detections), rgb.size)
    return detections


def face_centre(detection: Any) -> Centre:
    box = detection.bounding_box
    return (box.origin_x + box.width / 2, box.origin_y + box.height / 2)


def normalised_centre(centre: Centre, image_size: tuple[int, int]) -> Centre:
    width, height = image_size
    return (centre[0] / width, centre[1] / height)


def closest_face_id(
    face_centres: FaceCentres,
    point: Centre,
    used_ids: set[int],
) -> int | None:
    best_id = None
    best_distance = float("inf")

    for face_id, entries in face_centres.items():
        if face_id in used_ids:
            continue
        distance = min(
            float(np.hypot(point[0] - normalised[0], point[1] - normalised[1]))
            for _, _, normalised in entries
        )
        if distance < best_distance:
            best_id = face_id
            best_distance = distance

    if best_id is not None and best_distance <= MATCH_DISTANCE:
        LOGGER.debug("Matched face_id=%s distance=%.4f", best_id, best_distance)
        return best_id
    return None


def store_face_centres(
    face_centres: FaceCentres,
    detections: list[Any],
    image_index: int,
    image_size: tuple[int, int],
) -> tuple[FaceCentres, list[int]]:
    used_ids: set[int] = set()
    face_ids: list[int] = []

    for detection in detections:
        centre = face_centre(detection)
        normalised = normalised_centre(centre, image_size)
        face_id = closest_face_id(face_centres, normalised, used_ids)
        if face_id is None:
            face_id = max(face_centres, default=0) + 1
            LOGGER.debug("Created face_id=%s", face_id)

        used_ids.add(face_id)
        face_ids.append(face_id)
        LOGGER.debug(
            "Stored face_id=%s image=%d centre=%s normalised=%s",
            face_id,
            image_index,
            centre,
            normalised,
        )
        face_centres.setdefault(face_id, []).append((image_index, centre, normalised))

    return face_centres, face_ids


def annotate_detection(
    draw: ImageDraw.ImageDraw,
    detection: Any,
    width: int,
    height: int,
    eye_colour: str,
) -> None:
    for index, keypoint in enumerate(detection.keypoints or []):
        x = keypoint.x * width
        y = keypoint.y * height
        colour = eye_colour if index in EYE_KEYPOINT_INDICES else "red"
        draw.ellipse(
            (x - 5, y - 5, x + 5, y + 5),
            fill=colour,
            outline="white",
            width=1,
        )


def annotate_detections(
    image: Image.Image,
    detections: list[Any],
    eye_colour: str,
) -> Image.Image:
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    LOGGER.debug("Annotating %d detection(s)", len(detections))

    for detection in detections:
        annotate_detection(draw, detection, width, height, eye_colour)

    return annotated


def process(images: list[Image.Image]) -> Image.Image:
    if not images:
        LOGGER.error("No images supplied")
        raise ValueError("At least one image is required")

    LOGGER.info("Processing %d image(s)", len(images))
    LOGGER.info("Writing eye patches to %s", EYE_PATCH_DIR)
    EYE_PATCH_DIR.mkdir(parents=True, exist_ok=True)
    face_centres: FaceCentres = {}
    detections_by_frame: dict[int, list[Any]] = {}
    face_ids_by_frame: FaceIds = {}
    samples: list[EyeSample] = []
    blink_counts: list[int] = []
    blink_scores: list[float] = []
    face_counts: list[int] = []

    for image_index, image in tqdm.tqdm(enumerate(images), total=len(images)):
        detections = detect_faces(image)
        face_centres, frame_face_ids = store_face_centres(
            face_centres, detections, image_index, image.size
        )
        detections_by_frame[image_index] = detections
        face_ids_by_frame[image_index] = frame_face_ids
        count, score, frame_samples = analyse_eyes(
            image, detections, frame_face_ids, image_index
        )
        samples.extend(frame_samples)
        blink_counts.append(count)
        blink_scores.append(score)
        face_counts.append(len(detections))

    base_index = max(
        range(len(images)),
        key=lambda index: (
            blink_counts[index],
            blink_scores[index],
            face_counts[index],
            -index,
        ),
    )
    result = images[base_index].convert("RGB")
    patched = 0

    for detection_index, detection in enumerate(detections_by_frame[base_index]):
        face_id = face_ids_by_frame[base_index][detection_index]
        for eye_index, window in enumerate(eye_windows(detection, result.size)):
            base_closed = any(
                sample["image_index"] == base_index
                and sample["face_id"] == face_id
                and sample["eye_index"] == eye_index
                and sample["closed"]
                for sample in samples
            )
            if base_closed:
                continue

            target = padded_window(window, result.size)
            candidates = [
                sample
                for sample in samples
                if sample["image_index"] != base_index
                and sample["face_id"] == face_id
                and sample["eye_index"] == eye_index
                and sample["closed"]
            ]
            if not candidates:
                continue

            x1, y1, x2, y2 = target
            size = (x2 - x1, y2 - y1)
            target_pixels = np.asarray(
                result.crop(target).convert("RGB"), dtype=np.int16
            )
            best: EyeSample | None = None
            best_patch: Image.Image | None = None
            best_difference = -1.0
            for sample in candidates:
                patch = sample["patch"].convert("RGB").resize(
                    size, Image.Resampling.BILINEAR
                )
                difference = float(
                    np.abs(target_pixels - np.asarray(patch, dtype=np.int16)).mean()
                )
                if difference > best_difference:
                    best = sample
                    best_patch = patch
                    best_difference = difference

            if best is not None and best_patch is not None:
                result.paste(best_patch, (x1, y1))
                patched += 1
                LOGGER.debug(
                    "Patched face_id=%s eye=%d from frame=%d diff=%.2f",
                    face_id,
                    eye_index,
                    best["image_index"],
                    best_difference,
                )

    LOGGER.info(
        "Processed %d image(s); tracked %d face(s); base=%d blinks=%d patches=%d",
        len(images),
        len(face_centres),
        base_index,
        blink_counts[base_index],
        patched,
    )
    return result
