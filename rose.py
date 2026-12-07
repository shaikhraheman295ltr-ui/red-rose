#!/usr/bin/env python3
"""Red Rose - procedural 3D bouquet animation (NumPy + OpenCV + FFmpeg).

Developed by Suhail Khan.

    python rose.py                # 14 s video -> rose.mp4
    python rose.py --preview      # still frames
    python rose.py --width 540    # smaller, faster render
"""
import math
import multiprocessing as mp
import os
import subprocess
import sys

import cv2
import numpy as np


def _width():
    if "--width" in sys.argv:
        return max(180, int(sys.argv[sys.argv.index("--width") + 1]) // 2 * 2)
    return 1440


W = _width()
H = W * 16 // 9 // 2 * 2
FPS, DURATION = 30, 14.0
FRAMES = int(FPS * DURATION)
SS = 2                          # supersampling
K = W / 1080
UNIT = 300.0                    # design pixels (1080x1920 canvas) per world unit
DIST = 9.0


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def rgb(r, g, b):
    return np.array([r, g, b], np.float32) / 255


def mix(c, colour, t):
    return c + (colour - c) * np.clip(t, 0, 1)[..., None]


def at(px, py, z=0.0):
    """Design-canvas position -> world."""
    return np.array([(px - 540) / UNIT, (960 - py) / UNIT, z], np.float32)


def bez(p0, p1, p2, p3, t):
    t = np.asarray(t, np.float32)[..., None]
    s = 1 - t
    return s**3 * p0 + 3 * s * s * t * p1 + 3 * s * t * t * p2 + t**3 * p3


def noise(U, V, seed, fu, fv):
    g = np.random.RandomState(seed).rand(fu + 1, fv + 1).astype(np.float32)
    return cv2.remap(g, ((V + 1) / 2 * fv).astype(np.float32), (U * fu).astype(np.float32), cv2.INTER_LINEAR)


class Part:
    def __init__(self, shape, colour, start, span, hair=0, seed=0, gloss=0.08):
        self.shape, self.colour = shape, np.clip(colour, 0, 1).astype(np.float32)
        self.start, self.span, self.gloss = start, span, gloss
        rng = np.random.RandomState(seed)
        nu, nv = colour.shape[:2]
        # fuzz: (row, column, length, angle jitter, delay) along both edges
        self.hair = [(rng.randint(int(nu * 0.12), nu), 0 if rng.rand() < 0.5 else nv - 1,
                      rng.uniform(5, 21), rng.uniform(-0.9, 0.9), rng.rand()) for _ in range(hair)]



def rotation(rx=0.0, ry=0.0):
    """Flower tilt: rx leans the face up/down, ry left/right (local +z faces the camera)."""
    mx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], np.float32)
    my = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], np.float32)
    return mx @ my


def petal(base, rot, sc, s, start, seed, paint, nu=72, nv=49, gloss=0.08):
    """One cupped, curling petal in a flower's local frame.

    s: az (direction round the flower), t0/t1 (closed/open angle from the axis),
    length, width, curl (recurve), cup (wrap around the midrib) and optional
    twist, skew, asym, peak, base_r, base_h, ruffle, roll.
    """
    U, V = np.meshgrid(np.linspace(0, 1, nu, dtype=np.float32), np.linspace(-1, 1, nv, dtype=np.float32), indexing="ij")
    u = U[:, 0]
    ca, sa = math.cos(s["az"]), math.sin(s["az"])
    s0 = np.array([-sa, ca, 0], np.float32)
    peak = s.get("peak", 0.72)
    wp = np.sin(math.pi * u ** (math.log(0.5) / math.log(peak))).clip(0) ** 0.5 * 0.96 + 0.04 * (1 - u)
    ww = (s["width"] * wp)[:, None] * (1 + s.get("asym", 0.0) * np.sign(V))
    rng = np.random.RandomState(seed)
    phase = rng.rand() * 6
    col = paint(U, V, rng).astype(np.float32)
    base_r, base_h = s.get("base_r", 0.03), s.get("base_h", 0.0)
    skew, twist = s.get("skew", 0.0), s.get("twist", 0.0)
    ruffle, roll = s.get("ruffle", 0.0), s.get("roll", 0.0)

    def shape(bloom):
        th = s["t0"] + (s["t1"] - s["t0"]) * bloom + s["curl"] * u ** 1.4 * (0.35 + 0.65 * bloom)
        tan = np.stack([np.sin(th) * ca, np.sin(th) * sa, np.cos(th)], -1).astype(np.float32)
        mid = np.cumsum(tan, axis=0) * (s["length"] / (nu - 1))
        mid = mid - mid[:1] + np.array([ca * base_r, sa * base_r, base_h], np.float32)
        mid = mid + s0 * (skew * u ** 1.5)[:, None]
        n = np.cross(tan, s0)                                   # points into the flower
        tw = twist * u
        c, sn = np.cos(tw)[:, None], np.sin(tw)[:, None]
        lat, inw = c * s0 + sn * n, c * n - sn * s0
        psi = (s["cup"] * (1 - 0.35 * u) + 0.12) * (1.3 - 0.5 * bloom)
        rc = ww / psi[:, None]
        a = psi[:, None] * V
        p = mid[:, None, :] + lat[:, None, :] * (rc * np.sin(a))[..., None] + inw[:, None, :] * (rc * (1 - np.cos(a)))[..., None]
        if ruffle:
            p = p + inw[:, None, :] * (ruffle * np.sin(U * 16 + V * 6 + phase) * np.abs(V) ** 3 * U ** 2)[..., None]
        if roll:
            p = p - inw[:, None, :] * (roll * ease(0.72, 1, U) * (0.4 + 0.6 * np.abs(V)))[..., None]
        return (base + sc * (p @ rot.T)).astype(np.float32)

    return Part(shape, col, start, 2.4, seed=seed, gloss=gloss)


def leaf(a, b, width, start, seed, dark, light, serrate=0.0, pointed=0.8, gloss=0.08, curl=0.4):
    nu, nv = (110 if serrate else 70), 27
    U, V = np.meshgrid(np.linspace(0, 1, nu, dtype=np.float32), np.linspace(-1, 1, nv, dtype=np.float32), indexing="ij")
    axis = b - a
    side = unit(np.array([-axis[1], axis[0], 0], np.float32))
    w = width / UNIT * np.sin(math.pi * U ** 0.75).clip(0) ** pointed
    if serrate:
        w = w * (1 + serrate * (2 * ((U * 22) % 1) - 1))
    p = a + U[..., None] * axis + side * (V * w)[..., None]
    p[..., 2] += curl * np.sin(math.pi * U) + 0.5 * w * V ** 2
    rib = np.exp(-(V / 0.12) ** 2)
    col = mix(np.broadcast_to(dark, p.shape), light, rib * 0.9)
    veins = np.abs(np.cos((U * 9 - np.abs(V) * 2.2) * math.pi)) ** 18 * (1 - rib)
    col = mix(col, light, veins * 0.35)
    col = col * (0.85 + 0.3 * noise(U, V, seed, 24, 10))[..., None]
    p = p.astype(np.float32)
    return Part(lambda _: p, col, start, 2.0, gloss=gloss)


def tube(points, r0, r1, c0, c1, start, span=1.8, seed=0, nu=70, nv=13):
    U, V = np.meshgrid(np.linspace(0, 1, nu, dtype=np.float32), np.linspace(-1, 1, nv, dtype=np.float32), indexing="ij")
    pts = bez(*points, U[:, 0])
    tan = unit(np.gradient(pts, axis=0))
    a = unit(np.cross(tan, np.array([0, 0, 1], np.float32)))
    c = np.cross(tan, a)
    th = (V + 1) * math.pi
    rad = ((r0 + (r1 - r0) * U) / UNIT)[..., None]
    p = pts[:, None] + rad * (np.cos(th)[..., None] * a[:, None] + np.sin(th)[..., None] * c[:, None])
    col = c0 + (c1 - c0) * U[..., None]
    col = col * (0.85 + 0.3 * noise(U, V, seed, 50, 8))[..., None]
    p = p.astype(np.float32)
    return Part(lambda _: p, col, start, span, gloss=0.15)


def pod(a, b, radius, colour, tip_colour, start, seed, petals_open=0.0, hair=0, nu=96, nv=65):
    """Closed or loosening bud running from a to b."""
    U, V = np.meshgrid(np.linspace(0, 1, nu, dtype=np.float32), np.linspace(-1, 1, nv, dtype=np.float32), indexing="ij")
    axis = b - a
    side = unit(np.cross(axis, np.array([0, 0, 1], np.float32)))
    front = unit(np.cross(side, axis))
    th = (V + 1) * math.pi
    ridge = 1 + 0.09 * np.cos(3 * th) + petals_open * U**3 * (0.7 + 0.5 * np.cos(3 * th))
    r = radius / UNIT * np.sin(math.pi * U ** 0.8).clip(0) ** 0.7 * ridge + 0.02 * (1 - U)
    p = a + U[..., None] * axis + r[..., None] * (np.cos(th)[..., None] * side + np.sin(th)[..., None] * front)
    col = colour + (tip_colour - colour) * (np.abs(np.cos(1.5 * th)) ** 3 * np.sin(math.pi * U).clip(0))[..., None]
    ridges = np.abs(np.sin(3 * th)) ** 10 * np.sin(math.pi * U).clip(0)
    col = mix(col, colour * 0.35, ridges * 0.75)
    col = col * (0.78 + 0.44 * noise(U, V, seed, 45, 30))[..., None]
    col = mix(col, colour * 0.3, (noise(U, V, seed + 3, 55, 36) > 0.74) * 0.6)
    p = p.astype(np.float32)
    return Part(lambda _: p, col, start, 2.0, hair=hair, seed=seed)


# --------------------------------------------------------------------- scene
NAME = "rose"
STREAK = (0.55, 0.50, 1.0)       # BGR tint of the light threads behind the bouquet
BANDS = [(560, 330, 150), (600, 620, 230), (330, 840, 250),
         (600, 1060, 270), (520, 1230, 260), (660, 1420, 130)]
STEM_BASE = (612, 1645)

# centre, depth, scale, tilt x, tilt y, tone (0 crimson .. 1 coral)
ROSES = [((340, 560), 0.10, 0.82, -0.40, 0.30, 0.00),
         ((790, 735), 0.40, 0.74, -0.30, -0.35, 0.12),
         ((385, 1140), 0.70, 0.78, -0.45, 0.20, 0.05)]
# centre, depth, scale, tilt x, tilt y, start
BUDS = [((705, 300), -0.35, 0.50, -1.25, 0.25, 2.4),
        ((885, 1090), 0.20, 0.46, -0.90, 0.55, 3.2)]
LEAVES = [((625, 1480), (900, 1350), 60, -0.30), ((615, 1530), (290, 1500), 58, -0.30),
          ((640, 1420), (960, 1180), 56, -0.35), ((620, 1380), (150, 1330), 56, -0.45),
          ((655, 900), (980, 990), 60, -0.55), ((660, 640), (900, 440), 54, -0.55),
          ((640, 1560), (780, 1340), 48, -0.30)]


def rose_paint(f, tone):
    def paint(U, V, rng):
        sd = rng.randint(1000)
        c0 = rgb(128, 8, 36) * (1 - tone) + rgb(214, 56, 92) * tone
        col = np.broadcast_to(c0 * (0.78 + 0.22 * f), U.shape + (3,)).copy()
        col = mix(col, rgb(70, 3, 22), (1 - ease(0.0, 0.5, U)) * 0.8)                  # dark throat
        edge = ease(0.78, 1.0, np.abs(V)) * ease(0.3, 0.9, U) + ease(0.9, 1.0, U) * 0.7
        col = mix(col, rgb(232, 74, 100), edge * (0.25 + 0.45 * f))                    # lighter lip
        vein = np.abs(np.cos(V * 22)) ** 26 * np.sin(math.pi * U).clip(0)
        col = col * (1 - 0.14 * vein)[..., None]
        col = col * (0.90 + 0.2 * noise(U, V, sd, 7, 5))[..., None]
        return col * (0.96 + 0.08 * noise(U, V, sd + 1, 40, 26))[..., None]
    return paint


def sepal_paint(U, V, rng):
    col = np.broadcast_to(rgb(30, 100, 36), U.shape + (3,)).copy()
    col = mix(col, rgb(90, 160, 60), ease(0.3, 1.0, U) * 0.6)
    return col * (0.9 + 0.2 * noise(U, V, rng.randint(1000), 8, 5))[..., None]


def rose_specs(n=24, openness=1.0):
    """Golden-angle spiral: tight bud in the middle, rolled-back petals outside."""
    out = []
    for i in range(n):
        f = i / (n - 1)
        t0 = 0.08 + 0.32 * f
        t1 = t0 + (0.20 + 1.25 * f ** 1.1 - t0) * openness
        out.append(dict(f=f, az=i * 2.39996 + 0.1 * math.sin(i * 3.1), t0=t0, t1=t1,
                        length=0.46 + 0.58 * f, width=0.40 + 0.50 * f, curl=0.05 + 0.95 * f ** 1.6,
                        cup=2.0 - 1.1 * f, roll=0.10 * f ** 2, ruffle=0.03 * f, peak=0.78,
                        base_r=0.04 + 0.12 * f, base_h=0.05 * (1 - f)))
    return out


def sepal_specs():
    return [dict(az=k * 1.2566 + 0.3, t0=1.9, t1=2.1, length=0.62, width=0.11, curl=-0.5, cup=0.7,
                 peak=0.45, base_h=-0.08, base_r=0.06) for k in range(5)]


def thorn(pt, d, start, seed):
    return pod(pt, pt + d * 0.10, 7, rgb(120, 40, 30), rgb(176, 76, 52), start, seed, nu=10, nv=9)


def stem_pts(root, end, i):
    px, py = end[0] * UNIT + 540, 960 - end[1] * UNIT
    c1 = at(STEM_BASE[0] - 20 + 12 * i, 1350, -0.6)
    c2 = at((px + STEM_BASE[0]) / 2 + (90 if i == 4 else 0), py + (-80 if i == 4 else 220), -0.5)
    return [root, c1, c2, end]


def build_scene():
    scene, ends = [], []
    green0, green1 = rgb(16, 74, 24), rgb(66, 150, 40)
    root = at(*STEM_BASE, -0.6)
    for f, (centre, z, sc, rx, ry, tone) in enumerate(ROSES):
        R, base, start = rotation(rx, ry), at(*centre, z), 1.8 + 0.9 * f
        for i, s in enumerate(rose_specs()):
            scene.append(petal(base, R, sc, s, start + 0.07 * i, 100 * f + i, rose_paint(s["f"], tone)))
        for i, s in enumerate(sepal_specs()):
            scene.append(petal(base, R, sc, s, start + 0.5 + 0.05 * i, 900 + 10 * f + i, sepal_paint, nu=30, nv=15))
        ends.append(base - R @ np.array([0, 0, 0.3 * sc], np.float32))
    for f, (centre, z, sc, rx, ry, start) in enumerate(BUDS):
        R, base = rotation(rx, ry), at(*centre, z)
        for i, s in enumerate(rose_specs(11, 0.10)):
            scene.append(petal(base, R, sc, s, start + 0.08 * i, 500 + 20 * f + i, rose_paint(s["f"], 0.0), nu=56, nv=37))
        for i, s in enumerate(sepal_specs()):
            scene.append(petal(base, R, sc, s, start + 0.3 + 0.05 * i, 950 + 10 * f + i, sepal_paint, nu=30, nv=15))
        ends.append(base - R @ np.array([0, 0, 0.3 * sc], np.float32))

    for i, end in enumerate(ends):
        pts = stem_pts(root, end, i)
        scene.append(tube(pts, 13, 9, green0, green1, 0.15 * i, 2.2, seed=i))
        for j, t in enumerate((0.38, 0.55, 0.72)):
            side = 1 if (i + j) % 2 else -1
            d = unit(np.array([side, 0.35, 0.3], np.float32))
            scene.append(thorn(bez(*pts, t) + d * 0.03, d, 1.6 + 0.1 * j, 300 + 3 * i + j))
    for i, (a, b, w, z) in enumerate(LEAVES):
        scene.append(leaf(at(*a, z), at(*b, z + 0.1), w, 1.0 + 0.2 * i, 40 + i, rgb(22, 92, 34), rgb(60, 150, 56),
                          serrate=0.07, pointed=0.9, gloss=0.12))
    return scene


# ----------------------------------------------------------------- rendering
def camera(t):
    az = 0.20 * math.sin(2 * math.pi * (t / DURATION) - 1.1) * float(1 - 0.35 * ease(11, 14, t))
    el = 0.05 * math.sin(2 * math.pi * t / DURATION)
    ry = np.array([[math.cos(az), 0, math.sin(az)], [0, 1, 0], [-math.sin(az), 0, math.cos(az)]], np.float32)
    rx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)], [0, math.sin(el), math.cos(el)]], np.float32)
    zoom = 0.80 + 0.055 * float(ease(0, 11, t))
    return rx @ ry, zoom


def project(p, cam):
    rot, zoom = cam
    q = p @ rot.T
    z = DIST - q[..., 2]
    f = UNIT * DIST * K * SS * zoom
    return np.stack([W * SS / 2 + q[..., 0] / z * f, H * SS * 0.49 - (q[..., 1] - 0.15) / z * f], -1), z


def shade(p, col, rot, gloss):
    n = unit(np.cross(p[1:, 1:] - p[:-1, :-1], p[:-1, 1:] - p[1:, :-1])) @ rot.T
    n = np.where(n[..., 2:] < 0, -n, n)
    key = unit(np.array([-0.35, 0.55, 0.75], np.float32))
    diff = np.clip((n @ key + 0.3) / 1.3, 0, 1)[..., None]
    spec = np.clip(n @ unit(key + np.array([0, 0, 1], np.float32)), 0, 1)[..., None] ** 24
    base = 0.25 * (col[:-1, :-1] + col[1:, :-1] + col[1:, 1:] + col[:-1, 1:])
    return np.clip(base * (0.44 + 0.55 * diff) + spec * gloss, 0, 1)


def quads(a):
    return np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], axis=2)


def streaks(t):
    """Fine horizontal light threads behind the blooms."""
    layer = np.zeros((H, W, 3), np.uint8)
    rng = np.random.RandomState(21)
    grow = float(ease(0.8, 4.0, t))
    for _ in range(2200):
        band = rng.randint(0, len(BANDS))
        cx, cy, spread = BANDS[band]
        x = cx + rng.normal(0, 110) + 16 * math.sin(2.0 * t + rng.rand() * 6)
        y = cy + rng.normal(0, spread * 0.28)
        half = rng.uniform(30, 200) * grow
        v = rng.randint(55, 165) * grow * (0.75 + 0.25 * math.sin(3 * t + rng.rand() * 6))
        cam_y = (y - 960) * (0.80 + 0.055 * float(ease(0, 11, t))) + 960
        p0 = (int((x - half) * K * 8), int(cam_y * K * 8))
        p1 = (int((x + half) * K * 8), int(cam_y * K * 8))
        cv2.line(layer, p0, p1, (int(v * STREAK[0]), int(v * STREAK[1]), int(v * STREAK[2])), 1, cv2.LINE_AA, 3)
    return layer


SCENE = None


def init():
    global SCENE
    cv2.setNumThreads(1)
    SCENE = build_scene()


def render(frame):
    if SCENE is None:
        init()
    t = frame / FPS
    cam = camera(t)
    items_z, items = [], []

    for part in SCENE:
        if t < part.start:
            continue
        prog = float(ease(part.start, part.start + part.span, t))
        p = part.shape(float(ease(part.start + 0.6, part.start + 4.8, t)))
        xy, z = project(p, cam)
        nu, nv = p.shape[:2]
        u = (np.arange(nu - 1) + 0.5) / (nu - 1)
        jitter = np.random.RandomState(part.colour.shape[1]).rand(nu - 1, nv - 1)
        front = prog * 1.2 - u[:, None] - 0.14 * jitter         # grain-by-grain reveal
        mask = front > 0
        if not mask.any():
            continue
        col = shade(p, part.colour, cam[0], part.gloss)
        if prog < 0.999:
            col = np.clip(col + (np.exp(-(front / 0.05) ** 2) * (1 - prog))[..., None] * rgb(255, 170, 230), 0, 1)
        q = quads(xy)[mask]
        d = q - q.mean(axis=1, keepdims=True)
        q = q + 0.9 * d / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-3)
        qz = quads(z)[mask].mean(axis=1)
        for pts, depth, c in zip(np.rint(q * 8).astype(np.int32), qz, (col[mask][:, ::-1] * 255).astype(np.uint8).tolist()):
            items.append((pts, c, False))
            items_z.append(depth)

        for row, column, length, jit, delay in part.hair:
            if row / nu > prog * 1.2 - 0.2 * delay - 0.05:
                continue
            start = xy[row, column]
            inward = xy[row, nv // 2] if column in (0, nv - 1) else start
            out = start - inward
            norm = math.hypot(*out)
            if norm < 2:
                continue
            ang = math.atan2(out[1], out[0]) + jit + 0.08 * math.sin(2.5 * t + delay * 20)
            end = start + length * K * SS * np.array([math.cos(ang), math.sin(ang)])
            shade_k = 0.65 + 0.35 * delay
            items.append((np.rint(np.stack([start, end]) * 8).astype(np.int32),
                          (int(236 * shade_k), int(220 * shade_k), int(244 * shade_k)), True))
            items_z.append(z[row, column] - 0.015)

    back = streaks(t)
    big = cv2.resize(back, (W * SS, H * SS))
    for i in np.argsort(-np.asarray(items_z), kind="stable"):
        pts, colour, is_hair = items[i]
        if is_hair:
            cv2.polylines(big, [pts], False, colour, 1, cv2.LINE_AA, 3)
        else:
            cv2.fillConvexPoly(big, pts, colour, cv2.LINE_8, 3)
    img = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)

    glow = cv2.subtract(img, (190, 190, 190, 0))
    img = cv2.addWeighted(img, 1.0, cv2.GaussianBlur(glow, (0, 0), 9 * K), 0.34, 0)
    fade = float(ease(0, 0.5, t) * (1 - ease(DURATION - 0.6, DURATION, t)))
    return cv2.convertScaleAbs(img, alpha=fade)



def main():
    here = os.path.dirname(os.path.abspath(__file__))
    if "--preview" in sys.argv:
        for sec in (3.0, 6.0, 11.0):
            cv2.imwrite(os.path.join(here, f"preview_{sec}.png"), render(int(sec * FPS)))
        return
    out = os.path.join(here, NAME + ("" if W == 1440 else f"_{W}") + ".mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with mp.Pool(min(os.cpu_count(), 8), initializer=init) as pool:
        for i, img in enumerate(pool.imap(render, range(FRAMES), chunksize=2)):
            ff.stdin.write(img.tobytes())
            if (i + 1) % 30 == 0:
                print(f"{i + 1}/{FRAMES}", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print("saved", out)


if __name__ == "__main__":
    main()
