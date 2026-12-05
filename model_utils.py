"""Tìm (hoặc tải) model hand_landmarker.task của MediaPipe.
Chạy `python model_utils.py` để tải sẵn model vào models/ trước khi build exe."""
import sys
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
import os
import sys
import urllib.request

MODEL_NAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def _candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    if getattr(sys, "frozen", False):
        yield os.path.join(getattr(sys, "_MEIPASS", here), "models", MODEL_NAME)
        yield os.path.join(os.path.dirname(sys.executable), "models", MODEL_NAME)
    yield os.path.join(here, "models", MODEL_NAME)


def get_model_path(download: bool = True) -> str:
    for p in _candidates():
        if os.path.isfile(p):
            return p
    if not download:
        raise FileNotFoundError(MODEL_NAME)
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    dest_dir = os.path.join(base, "models")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, MODEL_NAME)
    print(f"Đang tải model (~8MB) từ {MODEL_URL} ...")
    urllib.request.urlretrieve(MODEL_URL, dest)
    return dest


if __name__ == "__main__":
    print("OK:", get_model_path(download=True))
