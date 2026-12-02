#!/usr/bin/env python3
"""
Gesture Reactions - versi Python dari fitur "Reactions" iPhone (FaceTime / video effects).

Gestur -> efek:
  jempol naik (1 tangan)        -> bubble jempol atas
  jempol turun (1 tangan)       -> bubble jempol bawah
  dua jempol naik (tahan)       -> kembang api
  dua jempol turun (tahan)      -> awan + hujan
  bentuk hati (dua tangan)      -> hati-hati melayang
  peace satu tangan             -> balon
  peace dua tangan              -> confetti
  jari metal / rock (index+kelingking) -> sinar laser

Install:
  pip install opencv-python numpy mediapipe   (Python 3.9 - 3.13 OK)
  Model hand_landmarker.task (~8 MB) didownload otomatis saat pertama dijalankan.

Jalankan:
  python gesture_reactions.py            # webcam default
  python gesture_reactions.py --cam 1    # kalau webcam ada di index lain

Tombol: q = keluar, d = mode debug (skeleton + status tiap jari).
"""
import argparse
import math
import os
import random
import time
import urllib.request
from collections import Counter, deque

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Smoothing: One Euro Filter (stabil saat tangan diam, tetap responsif saat gerak cepat)
# ----------------------------------------------------------------------------
class OneEuro:
    def __init__(self, min_cutoff=1.5, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        dt = max(dt, 1e-3)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * ((x - self.x) / dt) + (1 - a_d) * self.dx
        speed = np.linalg.norm(self.dx, axis=1, keepdims=True)  # per landmark (px/detik)
        a = self._alpha(self.min_cutoff + self.beta * speed, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


class HandTracker:
    """Cocokkan tiap tangan ke track sebelumnya (by posisi pergelangan) lalu haluskan landmark-nya."""

    def __init__(self):
        self.tracks = []

    def smooth(self, dets, now, dt, w):
        used, out = set(), []
        for d in dets:
            best, bd = None, 1e9
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                dd = float(np.linalg.norm(t["wrist"] - d[0, :2]))
                if dd < bd:
                    bd, best = dd, i
            if best is not None and bd < 0.25 * w and now - self.tracks[best]["t"] < 0.4:
                tr = self.tracks[best]
            else:
                tr = {"f": OneEuro(), "wrist": d[0, :2].copy(), "t": now}
                self.tracks.append(tr)
                best = len(self.tracks) - 1
            used.add(best)
            s = tr["f"](d, dt)
            tr["wrist"], tr["t"] = s[0, :2].copy(), now
            out.append(s)
        self.tracks = [t for t in self.tracks if now - t["t"] < 0.4]
        return out


class Debounce:
    """Hysteresis: butuh beberapa frame berturut-turut untuk masuk gestur baru, dan lebih lama untuk keluar."""

    def __init__(self, enter=5, leave=8):
        self.enter, self.leave = enter, leave
        self.cur, self.cand, self.n = None, None, 0

    def update(self, g):
        if g == self.cur:
            self.cand, self.n = None, 0
            return self.cur
        self.n = self.n + 1 if g == self.cand else 1
        self.cand = g
        if self.n >= (self.enter if g is not None else self.leave):
            self.cur, self.cand, self.n = g, None, 0
        return self.cur


# ----------------------------------------------------------------------------
# Deteksi gestur dari 21 landmark MediaPipe Hands (x, y, z dalam piksel)
# ----------------------------------------------------------------------------
FINGERS = {"I": (5, 6, 7, 8), "M": (9, 10, 11, 12), "R": (13, 14, 15, 16), "P": (17, 18, 19, 20)}


def dist(a, b):
    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    """Sudut di titik b (derajat). 180 = lurus."""
    v1, v2 = a - b, c - b
    cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return math.degrees(math.acos(float(np.clip(cosv, -1, 1))))


def finger_states(p):
    """Jari dianggap lurus kalau sendinya lurus (sudut) DAN ujungnya jauh dari pergelangan.
    Dua syarat ini tahan terhadap rotasi tangan dan sedikit miring ke kamera."""
    st = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        straight = (angle(p[mcp], p[pip], p[dip]) + angle(p[pip], p[dip], p[tip])) / 2
        reach = dist(p[tip], p[0]) / (dist(p[mcp], p[0]) + 1e-6)
        st[name] = straight > 150 and reach > 1.4
    return st


def hand_info(p):
    """Return (gesture, debug_text)."""
    size = dist(p[0], p[9])
    st = finger_states(p)
    thumb_ext = angle(p[2], p[3], p[4]) > 130 and dist(p[4], p[5]) > size * 0.35
    v = p[4][:2] - p[2][:2]
    deg = math.degrees(math.atan2(v[0], -v[1]))  # arah jempol: 0 = atas, 180 = bawah
    dbg = ("T" + ("+" if thumb_ext else "-") + " " + " ".join(k + ("+" if val else "-") for k, val in st.items())
           + " %dd" % deg)

    if st["I"] and st["P"] and not st["M"] and not st["R"]:
        return "ROCK", dbg
    if st["I"] and st["M"] and not st["R"] and not st["P"]:
        return "PEACE", dbg
    if thumb_ext and not any(st.values()):
        if abs(deg) < 50:
            return "THUMBS_UP", dbg
        if abs(deg) > 130:
            return "THUMBS_DOWN", dbg
    return None, dbg


def is_heart(pa, pb):
    a, b = pa[:, :2], pb[:, :2]
    size = (dist(a[0], a[9]) + dist(b[0], b[9])) / 2
    close = dist(a[4], b[4]) < size * 0.7 and dist(a[8], b[8]) < size * 0.9
    thumbs_lower = (a[4][1] + b[4][1]) / 2 > (a[8][1] + b[8][1]) / 2  # jempol di bawah ujung telunjuk
    return close and thumbs_lower


def detect(hands):
    """hands: list array (21,3). Return (label, anchor_xy)."""
    if not hands:
        return None, None
    singles = [hand_info(p)[0] for p in hands]
    anchor = np.mean([p[9][:2] for p in hands], axis=0)

    if len(hands) == 2:
        if is_heart(hands[0], hands[1]):
            return "HEART", anchor
        a, b = singles
        if a == b == "THUMBS_UP":
            return "FIREWORKS", anchor
        if a == b == "THUMBS_DOWN":
            return "RAIN", anchor
        if a == b == "PEACE":
            return "CONFETTI", anchor

    for pri in ("ROCK", "PEACE", "THUMBS_UP", "THUMBS_DOWN"):
        for g, p in zip(singles, hands):
            if g == pri:
                return ("BALLOONS" if pri == "PEACE" else pri), p[9][:2]
    return None, anchor


# ----------------------------------------------------------------------------
# Efek visual
# ----------------------------------------------------------------------------
def n_of(rate, dt):
    """Jumlah spawn per frame dari rate (per detik), dengan sisa acak."""
    x = rate * dt
    n = int(x)
    return n + (random.random() < x - n)


def rand_color():
    return tuple(int(c) for c in cv2.cvtColor(
        np.uint8([[[random.randint(0, 179), 230, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


class Fx:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ps = []
        self.fw_timer = 0.0
        self.laser_a = 0.0
        self.cloud_a = 0.0
        self.t = 0.0

        t = np.linspace(0, 2 * np.pi, 48)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        self.heart = np.stack([x, y], 1) / 17.0

        # mask awan statis (area atas layar)
        self.cloud_h = int(h * 0.32)
        m = np.zeros((self.cloud_h, w), np.float32)
        for cx, cy, r in [(.15, .02, .10), (.30, .05, .13), (.46, .0, .15), (.62, .05, .14),
                          (.78, .02, .13), (.92, .05, .10), (.5, .12, .20), (.25, .14, .15), (.75, .14, .15)]:
            cv2.circle(m, (int(cx * w), int(cy * h)), int(r * w * 0.6), 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 18)
        fade = np.clip((self.cloud_h - np.arange(self.cloud_h)) / (self.cloud_h * 0.35), 0, 1)[:, None]
        self.cloud_mask = (np.clip(m * 1.2, 0, 1) * fade)[..., None]

    # -- spawn ---------------------------------------------------------------
    def add(self, **kw):
        kw.setdefault("rot", 0.0)
        kw.setdefault("vr", 0.0)
        kw.setdefault("g", 0.0)
        kw["max"] = kw["life"]
        self.ps.append(kw)

    def spawn(self, effect, anchor, dt):
        w, h = self.w, self.h
        if effect == "HEART":
            ax, ay = anchor if anchor is not None else (w / 2, h / 2)
            for _ in range(n_of(14, dt)):
                self.add(k="heart", x=ax + random.uniform(-80, 80), y=ay + random.uniform(-40, 40),
                         vx=random.uniform(-40, 40), vy=random.uniform(-220, -90),
                         life=random.uniform(1.2, 2.2), size=random.uniform(12, 32), color=(40, 40, 235))
        elif effect == "CONFETTI":
            for _ in range(n_of(120, dt)):
                self.add(k="confetti", x=random.uniform(0, w), y=-10, vx=random.uniform(-60, 60),
                         vy=random.uniform(120, 320), life=6, size=random.uniform(6, 12), color=rand_color(),
                         rot=random.uniform(0, 6.28), vr=random.uniform(-8, 8))
        elif effect == "BALLOONS":
            for _ in range(n_of(3.5, dt)):
                self.add(k="balloon", x=random.uniform(0.05 * w, 0.95 * w), y=h + 60, vx=0,
                         vy=random.uniform(-230, -140), life=8, size=random.uniform(26, 40),
                         color=rand_color(), rot=random.uniform(0, 6.28))
        elif effect == "FIREWORKS":
            self.fw_timer -= dt
            if self.fw_timer <= 0:
                self.fw_timer = random.uniform(0.25, 0.6)
                cx, cy = random.uniform(0.15 * w, 0.85 * w), random.uniform(0.1 * h, 0.5 * h)
                col = rand_color()
                for _ in range(50):
                    a, s = random.uniform(0, 6.28), random.uniform(80, 340)
                    self.add(k="spark", x=cx, y=cy, vx=math.cos(a) * s, vy=math.sin(a) * s, g=260,
                             life=random.uniform(0.9, 1.6), size=4, color=col)
        elif effect == "RAIN":
            for _ in range(n_of(260, dt)):
                self.add(k="rain", x=random.uniform(0, w), y=self.cloud_h * random.uniform(0.5, 0.9),
                         vx=-40, vy=random.uniform(700, 1000), life=3, size=random.uniform(12, 26),
                         color=(255, 235, 205))

    # -- update + draw ---------------------------------------------------------
    def update(self, dt):
        w, h = self.w, self.h
        alive = []
        for p in self.ps:
            p["vy"] += p["g"] * dt
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["rot"] += p["vr"] * dt
            p["life"] -= dt
            if p["k"] == "balloon":
                p["x"] += math.sin(self.t * 2 + p["rot"]) * 0.8
            if p["life"] > 0 and -120 < p["y"] < h + 120 and -50 < p["x"] < w + 50:
                alive.append(p)
        self.ps = alive

    def draw_particles(self, frame):
        for p in self.ps:
            x, y, s, c = int(p["x"]), int(p["y"]), p["size"], p["color"]
            k = p["k"]
            if k == "heart":
                pts = (self.heart * s * (0.6 + 0.4 * min(1, p["life"] / p["max"] * 2)) + (x, y)).astype(np.int32)
                cv2.fillPoly(frame, [pts], c, cv2.LINE_AA)
            elif k == "confetti":
                r = p["rot"]
                rect = np.array([[-s, -s / 2], [s, -s / 2], [s, s / 2], [-s, s / 2]])
                rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
                cv2.fillConvexPoly(frame, (rect @ rot.T + (x, y)).astype(np.int32), c, cv2.LINE_AA)
            elif k == "balloon":
                cv2.line(frame, (x, y + int(s * 1.2)), (x, y + int(s * 3.2)), (230, 230, 230), 1, cv2.LINE_AA)
                cv2.ellipse(frame, (x, y), (int(s * 0.8), int(s)), 0, 0, 360, c, -1, cv2.LINE_AA)
                cv2.ellipse(frame, (x - int(s * .25), y - int(s * .3)), (int(s * .15), int(s * .3)),
                            20, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
            elif k == "spark":
                f = max(0.0, p["life"] / p["max"])
                col = tuple(int(v * f) for v in c)
                cv2.line(frame, (x, y), (int(x - p["vx"] * 0.03), int(y - p["vy"] * 0.03)), col, 2, cv2.LINE_AA)
                cv2.circle(frame, (x, y), max(1, int(s * f)), col, -1, cv2.LINE_AA)
            elif k == "rain":
                cv2.line(frame, (x, y), (int(x + 4), int(y - s * 1.3)), c, 3, cv2.LINE_AA)

    def draw_cloud(self, frame):
        if self.cloud_a < 0.01:
            return
        roi = frame[: self.cloud_h]
        a = self.cloud_mask * self.cloud_a
        cloud = np.full_like(roi, (205, 200, 200))
        frame[: self.cloud_h] = (roi * (1 - a) + cloud * a).astype(np.uint8)

    def draw_lasers(self, frame):
        if self.laser_a < 0.01:
            return frame
        w, h = self.w, self.h
        sw, sh = w // 4, h // 4
        glow = np.zeros((sh, sw, 3), np.uint8)
        origins = [(0, 0), (sw, 0), (0, sh * 0.5), (sw, sh * 0.5), (sw * 0.5, 0)]
        colors = [(255, 40, 220), (0, 150, 255), (60, 255, 90), (255, 190, 0), (255, 60, 80)]
        L = 3 * max(sw, sh)
        for i, (o, c) in enumerate(zip(origins, colors)):
            base = [math.pi / 4, 3 * math.pi / 4, 0.0, math.pi, math.pi / 2][i]
            a = base + 0.45 * math.sin(self.t * 1.6 + i * 1.7)
            end = (int(o[0] + L * math.cos(a)), int(o[1] + L * math.sin(a)))
            cv2.line(glow, (int(o[0]), int(o[1])), end, c, 6, cv2.LINE_AA)
        glow = cv2.add(glow, cv2.GaussianBlur(glow, (0, 0), 5))
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        dark = cv2.convertScaleAbs(frame, alpha=1 - 0.35 * self.laser_a)
        return cv2.add(dark, (glow * self.laser_a).astype(np.uint8))

    def step(self, frame, effect, anchor, dt):
        self.t += dt
        self.laser_a += ((1.0 if effect == "ROCK" else 0.0) - self.laser_a) * min(1, dt * 5)
        self.cloud_a += ((1.0 if effect == "RAIN" else 0.0) - self.cloud_a) * min(1, dt * 4)
        self.spawn(effect, anchor, dt)
        self.update(dt)
        frame = self.draw_lasers(frame)
        self.draw_cloud(frame)
        self.draw_particles(frame)
        return frame


def draw_bubble(frame, center, kind, age):
    """Bubble transparan dengan ikon jempol (digambar manual karena OpenCV tidak bisa emoji)."""
    r = int(46 * min(1.0, age / 0.25))
    if r < 6:
        return
    cx, cy = int(center[0]), int(center[1])
    ov = frame.copy()
    cv2.circle(ov, (cx, cy), r, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.35, frame, 0.65, 0, frame)
    cv2.circle(frame, (cx, cy), r, (255, 255, 255), 2, cv2.LINE_AA)

    k = r / 46.0
    sgn = 1 if kind == "THUMBS_UP" else -1

    def P(x, y):
        return int(cx + x * k), int(cy + sgn * y * k)

    white = (255, 255, 255)
    cv2.rectangle(frame, P(-24, 0), P(-14, 22), white, -1)    # lengan
    cv2.rectangle(frame, P(-11, 0), P(22, 22), white, -1)     # telapak/kepalan
    cv2.rectangle(frame, P(-9, -22), P(4, 2), white, -1)      # jempol
    cv2.circle(frame, P(-2.5, -22), int(6.5 * k), white, -1, cv2.LINE_AA)
    for yy in (7, 14):                                         # garis jari
        cv2.line(frame, P(-5, yy), P(22, yy), (200, 200, 200), 1, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Model MediaPipe (API baru "Tasks"; mp.solutions sudah dihapus di versi terbaru)
# ----------------------------------------------------------------------------
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                    (18, 19), (19, 20), (0, 17)]


def ensure_model(path=MODEL_PATH):
    """Download model sekali saja (~8 MB), disimpan di folder yang sama dengan script."""
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    print("Download model hand_landmarker.task (~8 MB) ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, path)
    except Exception as e:
        if os.path.exists(path):
            os.remove(path)
        raise SystemExit(f"Gagal download model: {e}\nDownload manual dari:\n  {MODEL_URL}\n"
                         f"lalu simpan di:\n  {path}")
    return path


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    import mediapipe as mp  # di-import di sini supaya modul lain bisa dites tanpa mediapipe
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    with open(ensure_model(), "rb") as f:
        model_bytes = f.read()
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.7, min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6))

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # FPS lebih tinggi di kebanyakan webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # kurangi lag
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Webcam tidak kebuka. Coba --cam 1 atau cek permission kamera.")
    h, w = frame.shape[:2]

    fx, tracker, deb = Fx(w, h), HandTracker(), Debounce()
    label, since, anchor = None, time.time(), (w / 2, h / 2)
    debug = False
    t0 = prev = time.time()
    last_ts = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror kayak kamera depan iPhone
        now = time.time()
        dt = min(now - prev, 0.1)
        prev = now

        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts_ms = max(int((now - t0) * 1000), last_ts + 1)  # timestamp harus selalu naik
        last_ts = ts_ms
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

        raw = [np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in hl]) for hl in res.hand_landmarks]
        pts = tracker.smooth(raw, now, dt, w)

        g, anc = detect(pts)
        stable = deb.update(g)
        if stable != label:
            label, since = stable, now
        if anc is not None:
            anchor = (float(anc[0]), float(anc[1]))
        held = now - since

        # tentukan bubble / efek
        effect, bubble = None, None
        if label in ("THUMBS_UP", "THUMBS_DOWN"):
            bubble = label
        elif label in ("FIREWORKS", "RAIN"):
            if held < 0.5:  # mirip iPhone: bubble dulu, efek muncul kalau ditahan
                bubble = "THUMBS_UP" if label == "FIREWORKS" else "THUMBS_DOWN"
            else:
                effect = label
        elif label:
            effect = label

        frame = fx.step(frame, effect, anchor, dt)
        if bubble:
            draw_bubble(frame, (anchor[0], max(60, anchor[1] - 130)), bubble, held)

        if debug:  # skeleton hasil smoothing + status tiap jari (+ = lurus, - = tertekuk)
            for p in pts:
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, (int(p[a][0]), int(p[a][1])), (int(p[b][0]), int(p[b][1])),
                             (0, 255, 0), 2, cv2.LINE_AA)
                gh, info = hand_info(p)
                cv2.putText(frame, f"{gh or '-'} | {info}", (int(p[0][0]) - 90, int(p[0][1]) + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"{label or '-'}   [q] keluar  [d] debug", (12, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Gesture Reactions", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            debug = not debug

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
