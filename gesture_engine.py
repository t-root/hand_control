"""Bộ máy nhận diện cử chỉ (thuần Python, không phụ thuộc MediaPipe/OpenCV).

Đầu vào mỗi khung hình: danh sách bàn tay, mỗi bàn tay là 21 điểm (x, y) chuẩn hoá 0..1
theo ảnh camera GỐC (chưa lật gương). Engine tự lật gương và ánh xạ vùng hoạt động.

Cử chỉ:
  * Chụm ngón cái + trỏ rồi thả nhanh        -> click trái (chụm 2 lần liên tiếp = double click)
  * Chụm ngón cái + trỏ, GIỮ rồi di chuyển   -> kéo thả (mouse down ... mouse up)
  * Hai tay cùng chụm ngón cái + trỏ (gần như cùng lúc) -> thu phóng: ra xa = phóng to, lại gần = thu nhỏ
  * Một tay chụm giữ yên, rồi tay kia chụm và kéo -> cuộn: kéo hướng nào cuộn hướng đó
  * Chụm ngón cái + giữa (trỏ mở)            -> click phải

Engine phát ra các Event: move / down / up / click / right_click / zoom.
Toạ độ trong Event là chuẩn hoá 0..1 trên màn hình đích.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_TIP, MIDDLE_MCP = 0, 4, 8, 12, 9


@dataclass
class Event:
    kind: str  # move | down | up | click | right_click | zoom
    x: float = 0.0
    y: float = 0.0
    value: float = 1.0  # với zoom: tỉ lệ thay đổi (>1 phóng to, <1 thu nhỏ)


@dataclass
class Config:
    pinch_on: float = 0.25    # tỉ lệ khoảng cách (ngón cái-trỏ)/(cỡ bàn tay) để coi là đang chụm
    pinch_off: float = 0.50    # vượt ngưỡng này mới coi là đã thả (hysteresis)
    margin: float = 0.10       # bỏ viền camera, vùng giữa ánh xạ ra toàn màn hình
    hold_time: float = 1.50    # giữ chụm lâu hơn mức này => bắt đầu kéo thả
    zoom_join: float = 0.30    # tay thứ hai chụm trong khoảng này sau tay đầu => zoom; muộn hơn => cuộn
    drag_dist: float = 0.025   # hoặc di chuyển quá mức này (đơn vị màn hình) => bắt đầu kéo thả
    zoom_deadzone: float = 0.01  # bỏ qua thay đổi khoảng cách nhỏ hơn 1%
    lost_timeout: float = 0.35  # mất tay quá lâu thì nhả chuột
    min_cutoff: float = 2.0    # One Euro filter: càng nhỏ càng mượt
    beta: float = 15.0         # One Euro filter: càng lớn càng bám nhanh khi di chuyển nhanh
    mirror: bool = True
    pinch_frames: int = 4      # phải chụm liên tục từng ấy khung hình mới tính (chống click nhầm)
    scroll_dead: float = 0.04  # vùng chết quanh điểm neo khi cuộn
    scroll_speed: float = 60.0  # số nấc cuộn mỗi giây khi lệch 1.0 màn hình


class OneEuro:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x, self.t, self.dx = None, None, 0.0

    def __call__(self, x: float, t: float) -> float:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.t, self.dx = x, t, 0.0
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class _Hand:
    lm: list
    wrist: tuple
    r_index: float
    r_middle: float
    pinch_idx: bool = False
    pinch_mid: bool = False
    point: tuple = (0.0, 0.0)  # điểm giữa ngón cái và trỏ (toạ độ chuẩn hoá màn hình)


@dataclass
class GestureEngine:
    cfg: Config = field(default_factory=Config)

    def __post_init__(self):
        self._fx = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self._fy = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self._prev: list[_Hand] = []
        self._state = "idle"  # idle | pending | drag | zoom | scroll
        self._t0 = 0.0
        self._pos0 = (0.5, 0.5)
        self._last_pos = (0.5, 0.5)
        self._zoom_prev = None
        self._zoom_acc = 1.0
        self._wait_release = False
        self._last_seen = 0.0
        self._prev_t = 0.0
        self._sc_anchor = None
        self._sc_mover = None
        self._sc_origin = None
        self._pinch_cnt = 0
        self._anchor = (0.5, 0.5)

    # ----- tiện ích -----
    def _map(self, p):
        x, y = p
        if self.cfg.mirror:
            x = 1.0 - x
        m = self.cfg.margin
        s = 1.0 - 2 * m
        return (min(1.0, max(0.0, (x - m) / s)), min(1.0, max(0.0, (y - m) / s)))

    def _build(self, raw_hands) -> list[_Hand]:
        hands = []
        for lm in raw_hands:
            size = max(_dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)
            h = _Hand(
                lm=lm,
                wrist=self._map(lm[WRIST]),
                r_index=_dist(lm[THUMB_TIP], lm[INDEX_TIP]) / size,
                r_middle=_dist(lm[THUMB_TIP], lm[MIDDLE_TIP]) / size,
            )
            mid = ((lm[THUMB_TIP][0] + lm[INDEX_TIP][0]) / 2, (lm[THUMB_TIP][1] + lm[INDEX_TIP][1]) / 2)
            h.point = self._map(mid)
            # hysteresis dựa trên trạng thái bàn tay gần nhất ở khung trước
            prev = min(self._prev, key=lambda p: _dist(p.wrist, h.wrist), default=None)
            if prev is not None and _dist(prev.wrist, h.wrist) > 0.25:
                prev = None
            was_idx = prev.pinch_idx if prev else False
            was_mid = prev.pinch_mid if prev else False
            c = self.cfg
            h.pinch_idx = h.r_index < (c.pinch_off if was_idx else c.pinch_on)
            h.pinch_mid = (
                h.r_middle < (c.pinch_off if was_mid else c.pinch_on)
                and h.r_index > c.pinch_off
            )
            hands.append(h)
        return hands

    # ----- vòng lặp chính -----
    def update(self, raw_hands, now: float) -> list[Event]:
        ev: list[Event] = []
        dt = min(max(now - self._prev_t, 0.0), 0.1) if self._prev_t else 0.033
        self._prev_t = now
        hands = self._build(raw_hands)
        self._prev = hands

        if not hands:
            if self._state != "idle" and now - self._last_seen > self.cfg.lost_timeout:
                self._release(ev)
                self._fx.reset()
                self._fy.reset()
            return ev
        self._last_seen = now

        pinched = [h for h in hands if h.pinch_idx]

        # buông cả hai tay (không còn ngón nào chụm) => xoá sạch trạng thái zoom/cuộn
        if not pinched and self._state in ("zoom", "scroll"):
            self._reset_multi()

        # --- hai tay cùng chụm: thu phóng ---
        if (len(pinched) >= 2 and self._state == "pending"
                and now - self._t0 >= self.cfg.zoom_join):
            # tay đầu đã chụm yên đủ lâu rồi tay kia mới chụm => chế độ cuộn
            self._state = "scroll"
            self._pinch_cnt = 0
            self._sc_anchor = min(pinched, key=lambda x: _dist(x.point, self._pos0)).point
            self._sc_mover = None
            self._sc_origin = None
        if self._state == "scroll":
            return self._scroll(pinched, dt, ev)

        if len(pinched) >= 2 and self._state in ("idle", "pending", "zoom"):
            a, b = pinched[0], pinched[1]
            d = max(_dist(a.point, b.point), 1e-4)
            cx, cy = (a.point[0] + b.point[0]) / 2, (a.point[1] + b.point[1]) / 2
            if self._state != "zoom":
                self._state = "zoom"
                self._zoom_prev = d
                self._zoom_acc = 1.0
                ev.append(Event("move", cx, cy))
            else:
                self._zoom_acc *= d / self._zoom_prev
                self._zoom_prev = d
                if abs(self._zoom_acc - 1.0) >= self.cfg.zoom_deadzone:
                    ev.append(Event("zoom", cx, cy, self._zoom_acc))
                    self._zoom_acc = 1.0
            self._last_pos = (cx, cy)
            return ev

        if self._state == "zoom":
            # thoát zoom: chờ thả hết các ngón rồi mới nhận click tiếp
            self._state = "idle"
            self._wait_release = True
        if self._wait_release:
            if pinched:
                return ev
            self._wait_release = False

        # --- một tay ---
        h = pinched[0] if pinched else hands[0]
        px = self._fx(h.point[0], now)
        py = self._fy(h.point[1], now)
        pos = (px, py)

        # Con trỏ luôn nằm giữa đầu ngón cái và ngón trỏ (kể cả lúc chụm)
        ev.append(Event("move", px, py))
        self._last_pos = pos

        self._pinch_cnt = self._pinch_cnt + 1 if h.pinch_idx else 0
        if self._state == "idle":
            if h.pinch_idx and self._pinch_cnt >= self.cfg.pinch_frames:
                self._state = "pending"
                self._t0 = now
                self._pos0 = pos
            else:
                if h.pinch_mid and not self._mid_held:
                    ev.append(Event("right_click", px, py))
                self._mid_held = h.pinch_mid
        elif self._state == "pending":
            if not h.pinch_idx:
                ev.append(Event("click", px, py))
                self._state = "idle"
            elif now - self._t0 >= self.cfg.hold_time or _dist(pos, self._pos0) > self.cfg.drag_dist:
                ev.append(Event("down", px, py))
                self._state = "drag"
        elif self._state == "drag":
            if not h.pinch_idx:
                ev.append(Event("up", px, py))
                self._state = "idle"
        return ev

    _mid_held = False

    def _scroll(self, pinched, dt, ev):
        """Tay neo chụm giữ yên; tay kia chụm rồi kéo => cuộn theo hướng kéo (kiểu cần gạt)."""
        anchor = min(pinched, key=lambda x: _dist(x.point, self._sc_anchor), default=None)
        if anchor is None or _dist(anchor.point, self._sc_anchor) > 0.3:
            # tay neo đã thả => thoát cuộn, chờ thả hết các ngón
            self._state = "idle"
            self._wait_release = True
            self._sc_mover = self._sc_origin = None
            return ev
        self._sc_anchor = anchor.point
        others = [h for h in pinched if h is not anchor]
        if not others:
            self._sc_mover = self._sc_origin = None  # tay kia thả: lần chụm sau sẽ đặt lại điểm gốc
            return ev
        m = others[0]
        if self._sc_origin is None:
            self._sc_origin = m.point
        self._sc_mover = m.point
        dead = self.cfg.scroll_dead

        def axis(o):
            return math.copysign(max(0.0, abs(o) - dead), o)
        sx = axis(m.point[0] - self._sc_origin[0])
        sy = axis(m.point[1] - self._sc_origin[1])
        if sx or sy:
            k = self.cfg.scroll_speed * dt
            ev.append(Event("scroll", sx * k, -sy * k))  # x>0: phải, y>0: lên
        return ev

    def _reset_multi(self):
        self._state = "idle"
        self._wait_release = False
        self._pinch_cnt = 0
        self._zoom_prev = None
        self._zoom_acc = 1.0
        self._sc_anchor = self._sc_mover = self._sc_origin = None

    def _release(self, ev: list[Event]):
        if self._state == "drag":
            ev.append(Event("up", *self._last_pos))
        self._reset_multi()
