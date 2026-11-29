import logging
from typing import Any

import tqdm
from PIL import Image

from .blink_types import EyeSample, FaceCentres, FaceIds
from .detection import detect_faces, store_face_centres
from .effects import apply_face_effects, redact_unblinking_eyes
from .eye import analyse_eyes, patch_open_eyes

LOGGER = logging.getLogger(__name__)


def select_base_frame(
    blink_counts: list[int],
    blink_scores: list[float],
    face_counts: list[int],
) -> int:
    return 0


def process(
    images: list[Image.Image],
    *,
    apply_hue_shift: bool = True,
    redact: bool = True,
    add_effects: bool = True,
) -> Image.Image:
    if not images:
        LOGGER.error("No images supplied")
        raise ValueError("At least one image is required")

    LOGGER.info("Processing %d image(s)", len(images))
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

    base_index = select_base_frame(blink_counts, blink_scores, face_counts)
    result = images[base_index].convert("RGB")
    patched = patch_open_eyes(
        result,
        samples,
        detections_by_frame[base_index],
        face_ids_by_frame[base_index],
        base_index,
        apply_hue_shift=apply_hue_shift,
    )
    redacted = 0
    if redact:
        redacted = redact_unblinking_eyes(
            result,
            samples,
            detections_by_frame[base_index],
            face_ids_by_frame[base_index],
        )
    effects = 0
    if add_effects:
        effects = apply_face_effects(
            result,
            detections_by_frame[base_index],
            face_ids_by_frame[base_index],
            samples,
        )

    LOGGER.info(
        "Processed %d image(s); tracked %d face(s); base=%d blinks=%d patches=%d redactions=%d effects=%d",
        len(images),
        len(face_centres),
        base_index,
        blink_counts[base_index],
        patched,
        redacted,
        effects,
    )
    return result


def process_graft(images: list[Image.Image]) -> Image.Image:
    return process(
        images,
        apply_hue_shift=False,
        redact=False,
        add_effects=False,
    )
