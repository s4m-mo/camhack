from collections.abc import Callable
from typing import Any, NamedTuple

from PIL import Image

Centre = tuple[float, float]
FaceCentre = tuple[int, Centre, Centre]
FaceCentres = dict[int, list[FaceCentre]]
FaceIds = dict[int, list[int]]
EyeSample = dict[str, Any]
Box = tuple[int, int, int, int]


class FaceEffectContext(NamedTuple):
    image: Image.Image
    detection: Any
    face_id: int
    samples: list[EyeSample]


FaceEffect = Callable[[FaceEffectContext], bool]
