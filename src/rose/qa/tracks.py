from __future__ import annotations

import base64

import cv2
import numpy as np

from . import recover as _recover


def patch(picture, box):
    im = cv2.imdecode(
        np.frombuffer(base64.b64decode(picture.split(",")[1]), np.uint8), 1
    )
    return _recover.appearance(im, box)
