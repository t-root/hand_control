"""Kiểm thử engine bằng bàn tay giả lập (không cần camera)."""
from gesture_engine import GestureEngine

def hand(cx, cy, pinch, middle=False, fist=False):
    """Bàn tay giả: cổ tay (0) và MCP giữa (9) cách nhau 0.2; ngón cái/trỏ chụm hoặc mở."""
    lm = [(cx, cy)] * 21
    lm = list(lm)
    lm[9] = (cx, cy - 0.2)
    gap = 0.02 if pinch else 0.18
    lm[4] = (cx - gap / 2, cy - 0.3)
    lm[8] = (cx + gap / 2, cy - 0.3)
    lm[12] = (cx - gap / 2 + 0.01, cy - 0.3) if middle else (cx + 0.2, cy - 0.5)
    if fist:  # nắm cả bàn tay: 4 đầu ngón gập về sát cổ tay
        for mcp in (5, 13, 17):
            lm[mcp] = (cx, cy - 0.2)
        for tip in (4, 8, 12, 16, 20):
            lm[tip] = (cx, cy - 0.05)
    return lm

def run(frames, dt=1 / 30):
    e, out, t = GestureEngine(), [], 0.0
    for hands in frames:
        out += [(round(t, 2), ev.kind) for ev in e.update(hands, t) if ev.kind != "move"]
        t += dt
    return out

def kinds(o): return [k for _, k in o]

# 1) chụm nhanh rồi thả => click
f = [[hand(.5, .6, False)]] * 5 + [[hand(.5, .6, True)]] * 4 + [[hand(.5, .6, False)]] * 5
assert kinds(run(f)) == ["click"], run(f)

# 2) chụm giữ lâu và di chuyển => down ... up
f = [[hand(.5, .6, False)]] * 5 + [[hand(.5 + i * .01, .6, True)] for i in range(20)] + [[hand(.7, .6, False)]] * 4
assert kinds(run(f)) == ["down", "up"], run(f)

# 3) hai tay chụm, kéo ra xa => zoom (không click/down)
f = [[hand(.35, .6, False), hand(.65, .6, False)]] * 3
f += [[hand(.4 - i * .01, .6, True), hand(.6 + i * .01, .6, True)] for i in range(15)]
f += [[hand(.2, .6, False), hand(.8, .6, False)]] * 4
o = kinds(run(f))
assert o and set(o) == {"zoom"}, o

# 4) chụm ngón cái + giữa => click phải
f = [[hand(.5, .6, False)]] * 3 + [[hand(.5, .6, False, middle=True)]] * 5
assert kinds(run(f)) == ["right_click"], run(f)

# 5) mất tay khi đang kéo => nhả chuột
e = GestureEngine(); t = 0.0
for _ in range(3): e.update([hand(.5, .6, False)], t); t += .033
for i in range(15): e.update([hand(.5 + i * .01, .6, True)], t); t += .033
ev = []
for _ in range(20): ev += e.update([], t); t += .033
assert [x.kind for x in ev] == ["up"], ev
# 6) cuộn: tay trái chụm giữ yên, rồi tay phải chụm và kéo sang phải & lên => scroll x>0, y>0; không click/down/zoom
e = GestureEngine(); t = 0.0; out = []
for i in range(70):
    left = hand(.3, .6, True)
    if i < 25:
        hs = [left]
    else:
        k = max(0, i - 35)
        hs = [left, hand(.7 - k * .01, .6 - k * .01, True)]
    out += [v for v in e.update(hs, t) if v.kind != "move"]; t += .033
sc = [v for v in out if v.kind == "scroll"]
assert sc and all(v.x > 0 and v.y > 0 for v in sc), out[:5]
assert {v.kind for v in out} == {"scroll"}, out[:5]
print("TAT CA TEST DAT")
# 7) buông cả hai tay => reset: sau zoom rồi buông, chụm 1 tay vẫn click bình thường
f = [[hand(.35, .6, False), hand(.65, .6, False)]] * 3
f += [[hand(.4 - i * .01, .6, True), hand(.6 + i * .01, .6, True)] for i in range(10)]
f += [[hand(.5, .6, False)]] * 3 + [[hand(.5, .6, True)]] * 4 + [[hand(.5, .6, False)]] * 4
o = kinds(run(f))
assert o[-1] == "click" and set(o[:-1]) <= {"zoom"}, o
print("TAT CA TEST DAT (7)")
