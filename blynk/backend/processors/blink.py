from functools import lru_cache
from pathlib import Path
from threading import Lock

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"
DETECTOR_LOCK = Lock()


@lru_cache(maxsize=1)
def get_detector():
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def process(images: list[Image.Image]) -> Image.Image:
    if not images:
        raise ValueError("At least one image is required")

    image = images[0].convert("RGB")
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.array(image),
    )

    with DETECTOR_LOCK:
        result = get_detector().detect(mp_image)

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width, height = image.size

    for detection in result.detections:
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

    return annotated
