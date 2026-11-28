import logging
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


Centre = tuple[float, float]
FaceCentre = tuple[int, Centre, Centre]
FaceCentres = dict[int, list[FaceCentre]]

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_full_range.tflite"
DETECTOR_LOCK = Lock()
MATCH_DISTANCE = 0.25
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_detector():
    LOGGER.debug("Creating face detector from %s", MODEL_PATH)
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.1,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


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
) -> FaceCentres:
    used_ids: set[int] = set()

    for detection in detections:
        centre = face_centre(detection)
        normalised = normalised_centre(centre, image_size)
        face_id = closest_face_id(face_centres, normalised, used_ids)
        if face_id is None:
            face_id = max(face_centres, default=0) + 1
            LOGGER.debug("Created face_id=%s", face_id)

        used_ids.add(face_id)
        LOGGER.debug(
            "Stored face_id=%s image=%d centre=%s normalised=%s",
            face_id,
            image_index,
            centre,
            normalised,
        )
        face_centres.setdefault(face_id, []).append((image_index, centre, normalised))

    return face_centres


def annotate_detection(
    draw: ImageDraw.ImageDraw,
    detection: Any,
    width: int,
    height: int,
) -> None:
    box = detection.bounding_box
    draw.rectangle(
        (
            box.origin_x,
            box.origin_y,
            box.origin_x + box.width,
            box.origin_y + box.height,
        ),
        outline="lime",
        width=3,
    )

    for keypoint in detection.keypoints or []:
        x = keypoint.x * width
        y = keypoint.y * height
        draw.ellipse(
            (x - 5, y - 5, x + 5, y + 5),
            fill="red",
            outline="white",
            width=1,
        )


def annotate_detections(image: Image.Image, detections: list[Any]) -> Image.Image:
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    LOGGER.debug("Annotating %d detection(s)", len(detections))

    for detection in detections:
        annotate_detection(draw, detection, width, height)

    return annotated


def process(images: list[Image.Image]) -> Image.Image:
    if not images:
        LOGGER.error("No images supplied")
        raise ValueError("At least one image is required")

    LOGGER.info("Processing %d image(s)", len(images))
    face_centres: FaceCentres = {}
    annotated = images[0].convert("RGB")

    for image_index, image in enumerate(images):
        detections = detect_faces(image)
        face_centres = store_face_centres(
            face_centres, detections, image_index, image.size
        )
        if image_index == 0:
            annotated = annotate_detections(image, detections)

    LOGGER.info(
        "Processed %d image(s); tracked %d face(s)", len(images), len(face_centres)
    )
    return annotated
