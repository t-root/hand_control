"""Điều khiển máy tính bằng cử chỉ tay qua webcam (MediaPipe Hand Landmarker).

Phím tắt trong cửa sổ xem trước:  P = tạm dừng/tiếp tục điều khiển,  Q / Esc = thoát.
"""
import sys
import threading
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gesture_engine import Config, GestureEngine
from model_utils import get_model_path

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def make_landmarker():
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=get_model_path()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(opts)


W, K = (255, 255, 255), (0, 0, 0)


def _line(f, p, q):
    cv2.line(f, p, q, K, 4)
    cv2.line(f, p, q, W, 2)


def draw(frame, hands, status):
    """Hình xem trước giữ màu camera; nét vẽ trắng viền đen."""
    h, w = frame.shape[:2]
    for lm in hands:
        pts = [(int(x * w), int(y * h)) for x, y in lm]
        for a, b in CONNECTIONS:
            _line(frame, pts[a], pts[b])
        for p in pts:
            cv2.circle(frame, p, 4, K, -1)
            cv2.circle(frame, p, 2, W, -1)
        _line(frame, pts[4], pts[8])
        mx, my = (pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2
        cv2.circle(frame, (mx, my), 9, K, 4)  # vị trí con trỏ
        cv2.circle(frame, (mx, my), 9, W, 2)
    cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, K, 4)
    cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, W, 2)


class LatestFrame:
    """Đọc camera ở luồng riêng, luôn giữ khung hình mới nhất => không bị trễ do hàng đợi."""

    def __init__(self, cap):
        self.cap, self.frame, self.seq, self.run = cap, None, 0, True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.seq = f, self.seq + 1

    def get(self, last_seq):
        while self.run:
            with self.lock:
                if self.seq != last_seq and self.frame is not None:
                    return self.frame, self.seq
            time.sleep(0.001)


def main():
    if sys.platform != "win32":
        print("Bản desktop hiện chỉ hỗ trợ Windows.")
        return 1
    from mouse_win import MouseController

    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # MJPG cho fps cao hơn
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Không mở được camera.")
        return 1

    landmarker = make_landmarker()
    engine = GestureEngine(Config())
    mouse = MouseController()
    paused = False
    last_action = "-"
    t_start = time.monotonic()
    last_ts = -1
    grabber = LatestFrame(cap)
    seq = 0
    show = True
    fps, fcount, ft = 0.0, 0, time.monotonic()

    try:
        while True:
            frame, seq = grabber.get(seq)
            now = time.monotonic()
            ts = int((now - t_start) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            hands = [[(p.x, p.y) for p in lm] for lm in res.hand_landmarks]

            events = engine.update(hands, now)
            if not paused:
                for e in events:
                    if e.kind == "move":
                        mouse.move(e.x, e.y)
                    elif e.kind == "down":
                        mouse.down()
                    elif e.kind == "up":
                        mouse.up()
                    elif e.kind == "click":
                        mouse.move(e.x, e.y)
                        mouse.click()
                    elif e.kind == "right_click":
                        mouse.right_click()
                    elif e.kind == "scroll":
                        mouse.scroll(e.x, e.y)
                    elif e.kind == "zoom":
                        mouse.move(e.x, e.y)
                        mouse.zoom(e.value)
                    if e.kind != "move":
                        last_action = e.kind
            elif mouse.is_down:
                mouse.up()

            fcount += 1
            if now - ft >= 1.0:
                fps, fcount, ft = fcount / (now - ft), 0, now
            win = "Hand Control (P: tam dung, V: an/hien hinh, Q: thoat)"
            if show:
                view = cv2.flip(frame, 1)
                mirrored = [[(1 - x, y) for x, y in lm] for lm in hands]
                draw(view, mirrored, f"{'TAM DUNG' if paused else 'DANG DIEU KHIEN'} | {fps:.0f} fps | hands={len(hands)} | {last_action}")
                cv2.imshow(win, view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("p"):
                paused = not paused
            if k == ord("v"):  # tắt hình xem trước để nhẹ máy hơn
                show = not show
                if not show:
                    cv2.destroyAllWindows()
                    cv2.namedWindow("Hand Control", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Hand Control", 220, 40)
                    cv2.imshow("Hand Control", __import__("numpy").zeros((40, 220, 3), "uint8"))
            if show and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        grabber.run = False
        mouse.release_all()
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
