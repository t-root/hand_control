"""Điều khiển chuột/zoom trên Windows bằng ctypes (không cần pyautogui)."""
import ctypes
import math
from ctypes import wintypes

user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
VK_CONTROL = 0x11
KEYEVENTF_KEYUP = 0x0002


class MouseController:
    def __init__(self, zoom_gain: float = 1.0):
        self.w = user32.GetSystemMetrics(0)
        self.h = user32.GetSystemMetrics(1)
        self.zoom_gain = zoom_gain
        self._wheel_acc = 0.0
        self._sx = 0.0
        self._sy = 0.0
        self.is_down = False

    def move(self, x: float, y: float):
        user32.SetCursorPos(int(x * (self.w - 1)), int(y * (self.h - 1)))

    def down(self):
        if not self.is_down:
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            self.is_down = True

    def up(self):
        if self.is_down:
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            self.is_down = False

    def click(self):
        user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def right_click(self):
        user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)

    def zoom(self, ratio: float):
        """ratio > 1: phóng to, < 1: thu nhỏ. Dùng Ctrl + lăn chuột (trình duyệt, ảnh, bản đồ, Office...)."""
        # ~10% mỗi nấc lăn
        notches = math.log(ratio) / math.log(1.1) * self.zoom_gain
        self._wheel_acc += notches * 120
        units = int(self._wheel_acc)
        if abs(units) < 40:
            return
        self._wheel_acc -= units
        user32.keybd_event(VK_CONTROL, 0, 0, 0)
        user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, ctypes.c_uint(units & 0xFFFFFFFF).value, 0)
        user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)

    def scroll(self, dx: float, dy: float):
        """dx>0 cuộn phải, dy>0 cuộn lên (đơn vị: nấc, có thể lẻ)."""
        self._sx += dx * 120
        self._sy += dy * 120
        for attr, flag in (("_sy", MOUSEEVENTF_WHEEL), ("_sx", MOUSEEVENTF_HWHEEL)):
            units = int(getattr(self, attr))
            if units:
                setattr(self, attr, getattr(self, attr) - units)
                user32.mouse_event(flag, 0, 0, units & 0xFFFFFFFF, 0)

    def release_all(self):
        self.up()
        user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
