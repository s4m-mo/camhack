import logging
import random
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .blink_types import EyeSample, FaceEffect, FaceEffectContext
from .eye import eye_windows, padded_window

LOGGER = logging.getLogger(__name__)

REDACTION_BAR_HEIGHT_RATIO = 0.3
Z_APPLY_PROBABILITY = 0.3
Z_MIN_CLOSED_PROBABILITY = 0.9
Z_COUNT = 3
Z_COLOUR = "blue"
Z_STROKE_WIDTH = 1
Z_START_X_RATIO = 0.92
Z_START_Y_RATIO = 0.03
Z_SIZE_RATIO = 0.11
Z_GROWTH_RATIO = 0.02
Z_STEP_X_RATIO = 0.08
Z_STEP_Y_RATIO = 0.12
Z_ZIGZAG_RATIO = 0.03

ARC_APPLY_PROBABILITY = 0.3
ARC_COUNT = 2
ARC_COLOUR = "red"
ARC_STROKE_WIDTH_RATIO = 0.02
ARC_FIRST_RADIUS_RATIO = 0.12
ARC_RADIUS_STEP_RATIO = 0.09
ARC_START_ANGLE = 180
ARC_END_ANGLE = 270


def faces_with_blinks(samples: list[EyeSample]) -> set[int]:
    return {sample["face_id"] for sample in samples if sample["closed"]}


def faces_without_blinks(samples: list[EyeSample]) -> set[int]:
    all_faces = {sample["face_id"] for sample in samples}
    return all_faces - faces_with_blinks(samples)


def faces_with_confident_blinks(samples: list[EyeSample]) -> set[int]:
    return {
        sample["face_id"]
        for sample in samples
        if sample["closed"] and sample["probability"] >= Z_MIN_CLOSED_PROBABILITY
    }


def redact_unblinking_eyes(
    image: Image.Image,
    samples: list[EyeSample],
    detections: list[Any],
    face_ids: list[int],
) -> int:
    unblinking = faces_without_blinks(samples)
    draw = ImageDraw.Draw(image)
    redacted = 0
    for detection_index, detection in enumerate(detections):
        face_id = face_ids[detection_index]
        if face_id not in unblinking:
            continue

        windows = [
            padded_window(window, image.size)
            for window in eye_windows(detection, image.size)
        ]
        if not windows:
            continue

        centre_y = sum((top + bottom) / 2 for _, top, _, bottom in windows) / len(
            windows
        )
        bar_height = max(
            1,
            round(
                sum(bottom - top for _, top, _, bottom in windows)
                / len(windows)
                * REDACTION_BAR_HEIGHT_RATIO
            ),
        )
        left = min(window[0] for window in windows)
        right = max(window[2] for window in windows)
        top = round(centre_y - bar_height / 2)
        draw.rectangle((left, top, right, top + bar_height), fill="black")
        redacted += 1
        LOGGER.debug("Redacted eyes for face_id=%s", face_id)
    return redacted


def draw_sleep_zs(context: FaceEffectContext) -> bool:
    box = context.detection.bounding_box
    image_width, image_height = context.image.size
    start_x = min(
        image_width - 1,
        max(0, round(box.origin_x + box.width * Z_START_X_RATIO)),
    )
    start_y = min(
        image_height - 1,
        max(0, round(box.origin_y + box.height * Z_START_Y_RATIO)),
    )
    step_x = box.width * Z_STEP_X_RATIO
    step_y = box.height * Z_STEP_Y_RATIO
    zigzag = box.height * Z_ZIGZAG_RATIO
    draw = ImageDraw.Draw(context.image)

    for index in range(Z_COUNT):
        size = max(10, round(box.height * (Z_SIZE_RATIO + Z_GROWTH_RATIO * index)))
        font = ImageFont.load_default(size=size)
        x = round(start_x + step_x * index)
        y = round(start_y - step_y * index + (zigzag if index % 2 else 0))
        draw.text(
            (x, y),
            "Z",
            fill=Z_COLOUR,
            font=font,
            stroke_width=Z_STROKE_WIDTH,
            stroke_fill=Z_COLOUR,
        )

    return True


def draw_sound_arcs(context: FaceEffectContext) -> bool:
    box = context.detection.bounding_box
    centre_x = round(box.origin_x)
    centre_y = round(box.origin_y)
    size = min(box.width, box.height)
    stroke_width = max(1, round(size * ARC_STROKE_WIDTH_RATIO))
    draw = ImageDraw.Draw(context.image)

    for index in range(ARC_COUNT):
        radius = max(
            stroke_width,
            round(size * (ARC_FIRST_RADIUS_RATIO + ARC_RADIUS_STEP_RATIO * index)),
        )
        bounds = (
            centre_x - radius,
            centre_y - radius,
            centre_x + radius,
            centre_y + radius,
        )
        draw.arc(
            bounds,
            start=ARC_START_ANGLE,
            end=ARC_END_ANGLE,
            fill=ARC_COLOUR,
            width=stroke_width,
        )

    return True


FACE_EFFECTS: tuple[tuple[FaceEffect, float], ...] = (
    (draw_sleep_zs, Z_APPLY_PROBABILITY),
    (draw_sound_arcs, ARC_APPLY_PROBABILITY),
)


def choose_face_effect(context: FaceEffectContext) -> FaceEffect | None:
    if context.face_id not in faces_with_confident_blinks(context.samples):
        return None

    roll = random.random()
    for effect, probability in FACE_EFFECTS:
        if roll < probability:
            return effect
        roll -= probability
    return None


def apply_face_effects(
    image: Image.Image,
    detections: list[Any],
    face_ids: list[int],
    samples: list[EyeSample],
) -> int:
    applied = 0
    for detection_index, detection in enumerate(detections):
        context = FaceEffectContext(
            image=image,
            detection=detection,
            face_id=face_ids[detection_index],
            samples=samples,
        )
        effect = choose_face_effect(context)
        if effect is None:
            continue
        if effect(context):
            applied += 1
            LOGGER.debug(
                "Applied %s to face_id=%s",
                effect.__name__,
                context.face_id,
            )
    return applied
