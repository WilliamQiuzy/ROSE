from __future__ import annotations

import cv2


def frames(path, ids):
    wanted = set(ids)
    if sorted(wanted) != ids:
        raise ValueError("Nonmonotone capture times")
    cap = cv2.VideoCapture(str(path))
    try:
        for j in range(ids[-1] + 1):
            if not cap.grab():
                raise ValueError("Video ended early")
            if j in wanted:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Missing frame")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                f = min(1.0, 384 / max(gray.shape))
                yield cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
