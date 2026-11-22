#!/usr/bin/env python3
"""Synthetic renders for the card and banknote reference test (docs/PREREG_CARD_BILL_DETECTION.md).

Usage:
    python scripts/render_card_bill.py --out DIR --first 1 --last 2000 [--workers 4]

Writes <DIR>/<seed>.jpg (the render, after JPEG compression) and <DIR>/<seed>.json (its truth). The same
generator serves the dev seeds (1-2000) and the held-out seeds (900001-902000); held-out seeds are refused
unless --held-out is given, so they cannot be rendered by accident before the frozen commit.

Each seed fixes everything. The kind of render follows from the seed alone: of every 20 consecutive seeds
starting at 1 mod 20, 7 are ID-1 cards, 7 US banknotes and 6 negatives; negatives cycle through the ten
negative types, so 2000 seeds give 700 cards, 700 banknotes and 60 negatives of each type.

Spec (from the pre-registration):
  * 1024 px longest side, portrait or landscape (4:3 raster); pinhole camera, focal length 0.75-1.25 x the
    longest side, principal point within 1 % of the centre (the truth carries these intrinsics);
  * reference area 4-25 % of the image (area of the projected straight-edge rectangle);
  * in-plane rotation 0-360 deg, tilt 0-40 deg about a random axis in the image plane;
  * brightness gradient on every render, a soft shadow in 30 %;
  * Gaussian blur sigma 0-1.5 px, Gaussian sensor noise sigma 1-4 levels, JPEG quality 70-95;
  * card faces solid / gradient / patterned in ten colours (white and near-black included), 30 % with an
    embossed number band and a chip, corners rounded at 3.18 mm;
  * banknote faces: procedural green or grey prints (guilloche lines, rosette, border band, dark portrait-like
    oval, seal, numerals) printed edge to edge. Not reproductions of any real note;
  * backgrounds: wood grain, fabric weave, desk laminate, granite speckle, paper;
  * negatives: none; a phone (black screen, 19.5:9, rounded corners), a book cover (1.5), a sticky note (1.0),
    a business card (89 x 51 mm), a coaster (round), a playing card (63 x 88 mm, rounded), a TV remote; a card or
    banknote cut off by the image border (15-50 % of its area outside).

Truth corners of a reference are the projection of its straight-edge rectangle (for a rounded card, the
intersection of the straight edges), clockwise on screen.
"""
import argparse
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

GENERATOR_VERSION = "card-bill-render/1"
LONG, SHORT = 1024, 768
HELD_OUT_FIRST = 900001

# (long mm, short mm, corner radius mm, shape)
OBJECTS = {
    "card": (85.60, 53.98, 3.18, "rrect"),
    "banknote": (156.0, 66.3, 0.0, "rrect"),
    "phone": (71.0 * 19.5 / 9.0, 71.0, 9.0, "rrect"),
    "book": (228.0, 152.0, 0.0, "rrect"),
    "sticky_note": (76.0, 76.0, 0.0, "rrect"),
    "business_card": (89.0, 51.0, 0.0, "rrect"),
    "coaster": (100.0, 100.0, 50.0, "circle"),
    "playing_card": (88.0, 63.0, 3.0, "rrect"),
    "tv_remote": (180.0, 45.0, 12.0, "rrect"),
}
NEG_TYPES = ["none", "phone", "book", "sticky_note", "business_card", "coaster", "playing_card", "tv_remote",
             "cut_card", "cut_banknote"]
BACKGROUNDS = ["wood", "fabric", "laminate", "granite", "paper"]
REFERENCE_NAME = {"card": "id1_card", "banknote": "us_banknote"}

CARD_COLOURS = {
    "white": (245, 245, 241), "near_black": (24, 24, 27), "navy": (22, 40, 92), "red": (178, 30, 38),
    "gold": (196, 160, 72), "silver": (184, 188, 192), "green": (30, 120, 70), "blue": (40, 110, 200),
    "purple": (96, 50, 140), "orange": (232, 120, 30),
}


def assignment(seed):
    slot = (seed - 1) % 20
    if slot < 7:
        return "card"
    if slot < 14:
        return "banknote"
    return NEG_TYPES[(((seed - 1) // 20) * 6 + (slot - 14)) % len(NEG_TYPES)]


# ------------------------------------------------------------------ helpers

def smooth_noise(rng, h, w, cell):
    gh, gw = max(2, int(h / cell) + 3), max(2, int(w / cell) + 3)
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    im = Image.fromarray(g, mode="F").resize((int(gw * cell), int(gh * cell)), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32)
    oy, ox = rng.integers(0, max(1, a.shape[0] - h)), rng.integers(0, max(1, a.shape[1] - w))
    return a[oy:oy + h, ox:ox + w]


def jitter(rng, colour, amount=12):
    return tuple(int(np.clip(c + rng.uniform(-amount, amount), 0, 255)) for c in colour)


def font(px):
    return ImageFont.load_default(size=max(6, int(round(px))))


def grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy + 0.5, xx + 0.5


# -------------------------------------------------------------- backgrounds

def bg_wood(rng, W, H):
    base = np.array([(150, 100, 60), (190, 140, 90), (110, 70, 40), (205, 170, 120), (90, 55, 35)][rng.integers(5)],
                    dtype=np.float32) * rng.uniform(0.85, 1.1)
    yy, xx = grid(H, W)
    ang = rng.uniform(0, math.pi)
    s = -xx * math.sin(ang) + yy * math.cos(ang)
    warp = smooth_noise(rng, H, W, 90) * rng.uniform(10, 35) + smooth_noise(rng, H, W, 20) * rng.uniform(1, 4)
    period = rng.uniform(6, 22)
    rings = np.sin(2 * math.pi * (s + warp) / period)
    rings = np.sign(rings) * np.abs(rings) ** 0.6
    fine = np.sin(2 * math.pi * (s + 0.5 * warp) / rng.uniform(1.8, 3.5))
    v = 1 + rng.uniform(0.06, 0.16) * rings + 0.03 * fine + 0.04 * smooth_noise(rng, H, W, 40) \
        + 0.02 * rng.standard_normal((H, W)).astype(np.float32)
    return base[None, None, :] * v[..., None]


def bg_fabric(rng, W, H):
    c1 = np.array(jitter(rng, [(60, 70, 110), (150, 40, 50), (90, 120, 80), (180, 170, 150), (40, 40, 45),
                               (200, 200, 205), (120, 90, 60)][rng.integers(7)], 25), dtype=np.float32)
    c2 = c1 * rng.uniform(0.75, 1.15)
    yy, xx = grid(H, W)
    p, ang = rng.uniform(3, 8), rng.uniform(0, math.pi)
    u = (xx * math.cos(ang) + yy * math.sin(ang)) / p
    v = (-xx * math.sin(ang) + yy * math.cos(ang)) / p
    iu, fu = np.floor(u), u - np.floor(u)
    iv, fv = np.floor(v), v - np.floor(v)
    over = ((iu + iv) % 2) == 0
    prof = np.where(over, np.sin(math.pi * fv), np.sin(math.pi * fu))
    col = np.where(over[..., None], c1[None, None, :], c2[None, None, :])
    v = 0.72 + 0.28 * prof + 0.05 * smooth_noise(rng, H, W, 60)
    return col * v[..., None]


def bg_laminate(rng, W, H):
    base = np.array(jitter(rng, [(232, 232, 228), (200, 200, 195), (215, 200, 175), (70, 70, 72), (28, 28, 30),
                                 (175, 150, 120), (120, 135, 140)][rng.integers(7)], 10), dtype=np.float32)
    v = 1 + 0.02 * smooth_noise(rng, H, W, 120) + 0.01 * smooth_noise(rng, H, W, 6) \
        + 0.008 * rng.standard_normal((H, W)).astype(np.float32)
    return base[None, None, :] * v[..., None]


def bg_granite(rng, W, H):
    base = np.array(jitter(rng, [(140, 138, 135), (110, 105, 105), (170, 160, 150), (70, 70, 75)][rng.integers(4)], 15),
                    dtype=np.float32)
    img = np.broadcast_to(base, (H, W, 3)).copy()
    img *= (1 + 0.05 * smooth_noise(rng, H, W, 50))[..., None]
    for colour, q, cell in [((25, 25, 28), 0.85, rng.uniform(1.5, 4)), ((225, 222, 215), 0.88, rng.uniform(1.5, 3.5)),
                            ((170, 110, 100), 0.93, rng.uniform(2, 5)), ((60, 60, 65), 0.8, rng.uniform(1, 2.5))]:
        n = smooth_noise(rng, H, W, cell)
        m = n > np.quantile(n, q)
        img[m] = np.array(colour, dtype=np.float32) * rng.uniform(0.9, 1.1)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    return np.asarray(out, dtype=np.float32)


def bg_paper(rng, W, H):
    base = np.array(jitter(rng, (244, 242, 236), 6), dtype=np.float32)
    v = 1 + 0.008 * smooth_noise(rng, H, W, 2.5) + 0.01 * smooth_noise(rng, H, W, 80) \
        + 0.006 * rng.standard_normal((H, W)).astype(np.float32)
    return base[None, None, :] * v[..., None]


BG_FUNCS = {"wood": bg_wood, "fabric": bg_fabric, "laminate": bg_laminate, "granite": bg_granite, "paper": bg_paper}


# ----------------------------------------------------------------- textures

def card_texture(rng, ppm):
    L, S, _, _ = OBJECTS["card"]
    tw, th = int(round(L * ppm)), int(round(S * ppm))
    names = list(CARD_COLOURS)
    cname = names[rng.integers(len(names))]
    c1 = np.array(jitter(rng, CARD_COLOURS[cname], 8), dtype=np.float32)
    c2 = np.array(jitter(rng, CARD_COLOURS[names[rng.integers(len(names))]], 8), dtype=np.float32)
    face = ["solid", "gradient", "patterned"][rng.integers(3)]
    yy, xx = grid(th, tw)
    if face == "solid":
        img = np.broadcast_to(c1, (th, tw, 3)).copy()
    elif face == "gradient":
        a = rng.uniform(0, 2 * math.pi)
        t = (xx * math.cos(a) + yy * math.sin(a))
        t = (t - t.min()) / (t.max() - t.min())
        img = c1[None, None, :] * (1 - t[..., None]) + c2[None, None, :] * t[..., None]
    else:
        kind = rng.integers(4)
        if kind == 0:  # stripes
            a, p = rng.uniform(0, math.pi), rng.uniform(2, 10) * ppm
            m = (np.sin(2 * math.pi * (xx * math.cos(a) + yy * math.sin(a)) / p) > 0).astype(np.float32)
        elif kind == 1:  # waves
            p = rng.uniform(3, 9) * ppm
            m = 0.5 + 0.5 * np.sin(2 * math.pi * (yy + 2 * ppm * np.sin(2 * math.pi * xx / (p * 3))) / p)
        elif kind == 2:  # rings
            cx, cy, p = rng.uniform(0, tw), rng.uniform(0, th), rng.uniform(3, 12) * ppm
            m = (np.sin(2 * math.pi * np.hypot(xx - cx, yy - cy) / p) > 0).astype(np.float32)
        else:  # dots
            p = rng.uniform(3, 7) * ppm
            m = ((np.hypot((xx % p) - p / 2, (yy % p) - p / 2) < p * 0.3)).astype(np.float32)
        img = c1[None, None, :] * (1 - m[..., None]) + c2[None, None, :] * m[..., None]
    img += rng.normal(0, 1.5, img.shape).astype(np.float32)
    emboss = bool(rng.random() < 0.3)
    if emboss:
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        # Chip: gold rounded rectangle with contact lines.
        x0, y0 = 0.1 * L * ppm, 0.36 * S * ppm
        cw, ch = 11 * ppm, 8.5 * ppm
        gold = jitter(rng, (210, 176, 90), 15)
        d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=1.5 * ppm, fill=gold, outline=(140, 110, 50), width=1)
        for fx in (0.35, 0.65):
            d.line([x0 + fx * cw, y0, x0 + fx * cw, y0 + ch], fill=(150, 120, 60), width=1)
        d.line([x0, y0 + ch / 2, x0 + cw, y0 + ch / 2], fill=(150, 120, 60), width=1)
        # Embossed number band: raised digits (highlight up-left, shadow down-right).
        digits = " ".join("".join(str(rng.integers(10)) for _ in range(4)) for _ in range(4))
        f = font(4.2 * ppm)
        tx, ty = 0.08 * L * ppm, 0.6 * S * ppm
        base = tuple(int(v) for v in np.clip(c1, 0, 255))
        hi = tuple(int(min(255, v + 70)) for v in base)
        lo = tuple(int(max(0, v - 70)) for v in base)
        tip = (230, 230, 230) if rng.random() < 0.5 else base
        d.text((tx - 1, ty - 1), digits, font=f, fill=hi)
        d.text((tx + 1, ty + 1), digits, font=f, fill=lo)
        d.text((tx, ty), digits, font=f, fill=tip)
        img = np.asarray(im, dtype=np.float32)
    return img, {"face": face, "colour": cname, "emboss": emboss}


def banknote_texture(rng, ppm):
    L, S, _, _ = OBJECTS["banknote"]
    tw, th = int(round(L * ppm)), int(round(S * ppm))
    tone = "green" if rng.random() < 0.5 else "grey"
    bg = jitter(rng, (198, 214, 190) if tone == "green" else (205, 205, 199), 8)
    ink = np.array(jitter(rng, (60, 95, 70) if tone == "green" else (70, 70, 72), 15), dtype=np.float32)
    im = Image.new("RGB", (tw, th), bg)
    d = ImageDraw.Draw(im)
    mix = lambda a: tuple(int(v) for v in np.array(bg, dtype=np.float32) * (1 - a) + ink * a)
    # Guilloche: wavy lines printed edge to edge.
    xs = np.arange(0, tw + 1, 2, dtype=np.float32)
    for _ in range(int(rng.integers(25, 60))):
        y0, a1, l1 = rng.uniform(-5, th + 5), rng.uniform(2, 12) * ppm / 6, rng.uniform(15, 60) * ppm
        a2, l2, p1, p2 = rng.uniform(0, 5) * ppm / 6, rng.uniform(5, 20) * ppm, rng.uniform(0, 6.3), rng.uniform(0, 6.3)
        ys = y0 + a1 * np.sin(2 * math.pi * xs / l1 + p1) + a2 * np.sin(2 * math.pi * xs / l2 + p2)
        d.line(list(zip(xs.tolist(), ys.tolist())), fill=mix(rng.uniform(0.2, 0.5)), width=1)
    # Rosette (epitrochoid).
    cx, cy = rng.uniform(0.2, 0.8) * tw, rng.uniform(0.3, 0.7) * th
    R, r, dd = rng.uniform(8, 14) * ppm, rng.uniform(1, 3) * ppm, rng.uniform(2, 6) * ppm
    t = np.linspace(0, 2 * math.pi * 12, 3000)
    px = cx + (R + r) * np.cos(t) - dd * np.cos((R + r) / r * t)
    py = cy + (R + r) * np.sin(t) - dd * np.sin((R + r) / r * t)
    d.line(list(zip(px.tolist(), py.tolist())), fill=mix(0.45), width=1)
    # Border band with hatching (a frame m mm from the edge, b mm wide).
    m, b = rng.uniform(1.5, 4) * ppm, rng.uniform(3, 6) * ppm
    band = Image.new("RGB", (tw, th), mix(rng.uniform(0.3, 0.6)))
    bd = ImageDraw.Draw(band)
    hatch = mix(0.8)
    for k in range(int(-th), int(tw), max(2, int(0.8 * ppm))):
        bd.line([k, 0, k + th, th], fill=hatch, width=1)
    mask = Image.new("L", (tw, th), 0)
    md = ImageDraw.Draw(mask)
    md.rectangle([m, m, tw - m, th - m], fill=255)
    md.rectangle([m + b, m + b, tw - m - b, th - m - b], fill=0)
    im = Image.composite(band, im, mask)
    d = ImageDraw.Draw(im)
    # Portrait-like dark oval with lighter strokes.
    ox, oy = rng.uniform(0.44, 0.56) * tw, th / 2
    ax, ay = rng.uniform(13, 17) * ppm, rng.uniform(18, 23) * ppm
    for k in range(12, 0, -1):
        a = 0.95 - 0.04 * (12 - k)
        d.ellipse([ox - ax * k / 12, oy - ay * k / 12, ox + ax * k / 12, oy + ay * k / 12], fill=mix(a))
    for _ in range(int(rng.integers(20, 50))):
        x1, y1 = ox + rng.uniform(-0.7, 0.7) * ax, oy + rng.uniform(-0.8, 0.8) * ay
        d.line([x1, y1, x1 + rng.uniform(-8, 8) * ppm / 6, y1 + rng.uniform(-8, 8) * ppm / 6], fill=mix(0.5), width=1)
    # Seal and numerals.
    sx, sy, sr = rng.choice([0.22, 0.78]) * tw, rng.uniform(0.4, 0.6) * th, rng.uniform(6, 9) * ppm
    d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], outline=mix(0.8), width=2)
    for k in range(24):
        a = 2 * math.pi * k / 24
        d.line([sx, sy, sx + sr * math.cos(a), sy + sr * math.sin(a)], fill=mix(0.6), width=1)
    denom = ["1", "2", "5", "10", "20", "50", "100"][rng.integers(7)]
    f = font(9 * ppm)
    for (fx, fy) in ((0.04, 0.12), (0.86, 0.12), (0.04, 0.62), (0.86, 0.62)):
        d.text((fx * tw + m + b - 0.04 * tw, fy * th), denom, font=f, fill=mix(0.9))
    d.text((rng.choice([0.62, 0.3]) * tw, 0.45 * th), denom, font=font(16 * ppm), fill=mix(0.75))
    img = np.asarray(im, dtype=np.float32) + rng.normal(0, 2.0, (th, tw, 3)).astype(np.float32)
    return img, {"face": tone, "colour": tone, "emboss": False}


def distractor_texture(rng, kind, ppm):
    L, S, r, _ = OBJECTS[kind]
    tw, th = int(round(L * ppm)), int(round(S * ppm))
    if kind == "phone":
        frame = jitter(rng, [(150, 150, 155), (40, 40, 42), (200, 190, 170), (90, 95, 110)][rng.integers(4)], 10)
        im = Image.new("RGB", (tw, th), frame)
        d = ImageDraw.Draw(im)
        inset = 1.8 * ppm
        d.rounded_rectangle([inset, inset, tw - inset, th - inset], radius=(r - 1.8) * ppm, fill=(12, 12, 14))
        img = np.asarray(im, dtype=np.float32).copy()
        yy, xx = grid(th, tw)
        img += (6 * (xx / tw))[..., None]  # faint reflection on the screen
    elif kind == "book":
        c = jitter(rng, [(30, 60, 120), (150, 30, 30), (230, 220, 200), (20, 20, 20), (60, 120, 80)][rng.integers(5)], 20)
        im = Image.new("RGB", (tw, th), c)
        d = ImageDraw.Draw(im)
        t = tuple(255 - v for v in c)
        d.rectangle([0.1 * tw, 0.15 * th, 0.9 * tw, 0.3 * th], fill=t)
        d.text((0.12 * tw, 0.17 * th), "TITLE", font=font(0.1 * th), fill=c)
        d.rectangle([0.2 * tw, 0.8 * th, 0.8 * tw, 0.84 * th], fill=t)
        img = np.asarray(im, dtype=np.float32)
    elif kind == "sticky_note":
        c = jitter(rng, [(250, 236, 120), (250, 170, 200), (150, 210, 240), (170, 230, 150)][rng.integers(4)], 8)
        im = Image.new("RGB", (tw, th), c)
        d = ImageDraw.Draw(im)
        for k in range(int(rng.integers(0, 4))):
            y = (0.25 + 0.18 * k) * th
            d.line([(0.15 * tw, y), (rng.uniform(0.5, 0.85) * tw, y + rng.uniform(-5, 5))], fill=(40, 40, 120), width=2)
        img = np.asarray(im, dtype=np.float32)
    elif kind == "business_card":
        c = jitter(rng, [(248, 248, 245), (240, 232, 210), (30, 30, 35), (40, 70, 130), (200, 40, 40)][rng.integers(5)], 6)
        im = Image.new("RGB", (tw, th), c)
        d = ImageDraw.Draw(im)
        ink = (20, 20, 20) if sum(c) > 380 else (235, 235, 235)
        d.text((0.08 * tw, 0.12 * th), "Name Surname", font=font(0.11 * th), fill=ink)
        for k in range(3):
            d.rectangle([0.08 * tw, (0.55 + 0.12 * k) * th, rng.uniform(0.4, 0.7) * tw, (0.59 + 0.12 * k) * th], fill=ink)
        d.ellipse([0.72 * tw, 0.12 * th, 0.9 * tw, 0.12 * th + 0.18 * tw], fill=jitter(rng, (200, 120, 30), 60))
        img = np.asarray(im, dtype=np.float32)
    elif kind == "coaster":
        cork = rng.random() < 0.5
        c = (180, 140, 95) if cork else jitter(rng, [(40, 40, 45), (200, 60, 50), (60, 90, 150), (230, 230, 225)][rng.integers(4)], 10)
        img = np.broadcast_to(np.array(c, dtype=np.float32), (th, tw, 3)).copy()
        if cork:
            img *= (1 + 0.12 * rng.standard_normal((th, tw)).astype(np.float32))[..., None]
        else:
            yy, xx = grid(th, tw)
            rr = np.hypot(xx - tw / 2, yy - th / 2)
            img *= (1 - 0.15 * ((rr > 0.4 * tw) & (rr < 0.44 * tw)))[..., None]
    elif kind == "playing_card":
        im = Image.new("RGB", (tw, th), (246, 246, 242))
        d = ImageDraw.Draw(im)
        ink = (190, 20, 30) if rng.random() < 0.5 else (15, 15, 15)
        d.text((0.05 * tw, 0.05 * th), "K", font=font(0.16 * th), fill=ink)
        d.text((0.88 * tw, 0.75 * th), "K", font=font(0.16 * th), fill=ink)
        for k in range(int(rng.integers(2, 10))):
            x, y = rng.uniform(0.3, 0.7) * tw, rng.uniform(0.2, 0.8) * th
            d.ellipse([x - 0.05 * th, y - 0.05 * th, x + 0.05 * th, y + 0.05 * th], fill=ink)
        img = np.asarray(im, dtype=np.float32)
    elif kind == "tv_remote":
        c = jitter(rng, [(35, 35, 38), (60, 60, 65), (200, 200, 200)][rng.integers(3)], 8)
        im = Image.new("RGB", (tw, th), c)
        d = ImageDraw.Draw(im)
        bc = tuple(min(255, v + 60) if sum(c) < 400 else v - 90 for v in c)
        for i in range(10):
            for j in range(3):
                x, y = (0.2 + 0.065 * i) * tw, (0.25 + 0.25 * j) * th
                d.ellipse([x - 0.06 * th, y - 0.06 * th, x + 0.06 * th, y + 0.06 * th], fill=bc)
        d.ellipse([0.06 * tw, 0.3 * th, 0.06 * tw + 0.4 * th, 0.7 * th], fill=(170, 30, 30))
        img = np.asarray(im, dtype=np.float32)
    else:
        raise ValueError(kind)
    img = img + rng.normal(0, 1.5, img.shape).astype(np.float32)
    return img, {"face": kind, "colour": None, "emboss": False}


# ------------------------------------------------------------------ geometry

def rotation(roll, tilt, axis_angle):
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    a = np.array([math.cos(axis_angle), math.sin(axis_angle), 0.0])
    kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    rt = np.eye(3) + math.sin(tilt) * kx + (1 - math.cos(tilt)) * kx @ kx
    return rt @ rz


def homography(K, R, T):
    return K @ np.column_stack([R[:, 0], R[:, 1], T])


def project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def poly_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def rect_corners(L, S):
    return np.array([[-L / 2, -S / 2], [L / 2, -S / 2], [L / 2, S / 2], [-L / 2, S / 2]])


def inside_shape(u, v, L, S, r, shape):
    if shape == "circle":
        return u * u + v * v <= (L / 2) ** 2
    au, av = np.abs(u), np.abs(v)
    ok = (au <= L / 2) & (av <= S / 2)
    if r > 0:
        dx = np.maximum(au - (L / 2 - r), 0)
        dy = np.maximum(av - (S / 2 - r), 0)
        ok &= dx * dx + dy * dy <= r * r
    return ok


def outside_fraction(H, L, S, r, shape, W, Hh):
    u, v = np.meshgrid(np.linspace(-L / 2, L / 2, 41), np.linspace(-S / 2, S / 2, 21))
    u, v = u.ravel(), v.ravel()
    keep = inside_shape(u, v, L, S, r, shape)
    p = project(H, np.column_stack([u[keep], v[keep]]))
    out = (p[:, 0] < 0) | (p[:, 0] > W) | (p[:, 1] < 0) | (p[:, 1] > Hh)
    return float(out.mean())


def pose(rng, K, W, Hh, obj, mode):
    """Sample roll, tilt, size and position. mode 'inside': whole object at least 6 px inside the image;
    'cut': 15-50 % of its area outside."""
    L, S, r, shape = OBJECTS[obj]
    Kinv = np.linalg.inv(K)
    for _ in range(500):
        roll, tilt, axis = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(0, 40)), rng.uniform(0, 2 * math.pi)
        area_target = rng.uniform(0.04, 0.25)
        R = rotation(roll, tilt, axis)
        for _ in range(30):
            px, py = rng.uniform(0, W), rng.uniform(0, Hh)
            d = Kinv @ np.array([px, py, 1.0])
            Z = 1000.0
            for _ in range(5):
                T = d * Z
                q = project(homography(K, R, T), rect_corners(L, S))
                Z *= math.sqrt(poly_area(q) / (area_target * W * Hh))
            T = d * Z
            H = homography(K, R, T)
            q = project(H, rect_corners(L, S))
            if mode == "inside":
                if q[:, 0].min() >= 6 and q[:, 1].min() >= 6 and q[:, 0].max() <= W - 6 and q[:, 1].max() <= Hh - 6:
                    return R, T, H, q, math.degrees(roll), math.degrees(tilt), poly_area(q) / (W * Hh)
            else:
                f = outside_fraction(H, L, S, r, shape, W, Hh)
                if 0.15 <= f <= 0.5:
                    return R, T, H, q, math.degrees(roll), math.degrees(tilt), poly_area(q) / (W * Hh)
    raise RuntimeError("no pose found")


# ---------------------------------------------------------------- rendering

def render_object(H, tex, ppm, obj, W, Hh, ss=3):
    """Supersampled alpha and premultiplied colour of the object over its image bounding box."""
    L, S, r, shape = OBJECTS[obj]
    q = project(H, rect_corners(L, S))
    x0, y0 = max(0, int(math.floor(q[:, 0].min())) - 2), max(0, int(math.floor(q[:, 1].min())) - 2)
    x1, y1 = min(W, int(math.ceil(q[:, 0].max())) + 2), min(Hh, int(math.ceil(q[:, 1].max())) + 2)
    Hinv = np.linalg.inv(H)
    th, tw = tex.shape[:2]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    alpha = np.zeros(xx.shape)
    colour = np.zeros(xx.shape + (3,))
    for i in range(ss):
        for j in range(ss):
            X, Y = xx + (j + 0.5) / ss, yy + (i + 0.5) / ss
            den = Hinv[2, 0] * X + Hinv[2, 1] * Y + Hinv[2, 2]
            u = (Hinv[0, 0] * X + Hinv[0, 1] * Y + Hinv[0, 2]) / den
            v = (Hinv[1, 0] * X + Hinv[1, 1] * Y + Hinv[1, 2]) / den
            m = inside_shape(u, v, L, S, r, shape)
            tx = np.clip((u + L / 2) * ppm - 0.5, 0, tw - 1.001)
            ty = np.clip((v + S / 2) * ppm - 0.5, 0, th - 1.001)
            ix, iy = tx.astype(np.int64), ty.astype(np.int64)
            ax, ay = (tx - ix)[..., None], (ty - iy)[..., None]
            c = (tex[iy, ix] * (1 - ax) + tex[iy, ix + 1] * ax) * (1 - ay) \
                + (tex[iy + 1, ix] * (1 - ax) + tex[iy + 1, ix + 1] * ax) * ay
            alpha += m
            colour += c * m[..., None]
    n = ss * ss
    return (x0, y0, x1, y1), alpha / n, colour / n


def render(seed):
    kind = assignment(seed)
    rng = np.random.default_rng([seed, 0xCA4DB111])
    portrait = bool(rng.random() < 0.5)
    W, Hh = (SHORT, LONG) if portrait else (LONG, SHORT)
    f = rng.uniform(0.75, 1.25) * LONG
    cx, cy = W / 2 + rng.uniform(-0.01, 0.01) * W, Hh / 2 + rng.uniform(-0.01, 0.01) * Hh
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    background = BACKGROUNDS[rng.integers(len(BACKGROUNDS))]
    img = BG_FUNCS[background](rng, W, Hh).astype(np.float64)

    obj = {"card": "card", "banknote": "banknote", "cut_card": "card", "cut_banknote": "banknote"}.get(kind, kind)
    truth = {"seed": seed, "generator": GENERATOR_VERSION, "kind": kind if kind in ("card", "banknote") else "negative",
             "negative_type": None if kind in ("card", "banknote") else kind, "reference": REFERENCE_NAME.get(kind),
             "object": None if obj == "none" else obj, "background": background, "image_size": [W, Hh],
             "intrinsics": {"fx": f, "fy": f, "cx": cx, "cy": cy, "width": W, "height": Hh}}
    shadow = bool(rng.random() < 0.3)
    if obj != "none":
        ppm = {"card": 8.0, "banknote": 6.0}.get(obj, 5.0)
        if obj == "card":
            tex, info = card_texture(rng, ppm)
        elif obj == "banknote":
            tex, info = banknote_texture(rng, ppm)
        else:
            tex, info = distractor_texture(rng, obj, ppm)
        R, T, H, q, roll, tilt, area = pose(rng, K, W, Hh, obj, "cut" if kind.startswith("cut_") else "inside")
        (x0, y0, x1, y1), alpha, colour = render_object(H, tex.astype(np.float64), ppm, obj, W, Hh)
        if shadow:
            full = np.zeros((Hh, W), dtype=np.float32)
            full[y0:y1, x0:x1] = alpha
            sigma = rng.uniform(4, 12)
            dx, dy = int(round(rng.uniform(-12, 12))), int(round(rng.uniform(-12, 12)))
            pad = 16
            big = np.zeros((Hh + 2 * pad, W + 2 * pad), dtype=np.float32)
            big[pad + dy:pad + dy + Hh, pad + dx:pad + dx + W] = full
            blurred = np.asarray(Image.fromarray((big * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)),
                                 dtype=np.float64)[pad:pad + Hh, pad:pad + W] / 255
            img *= (1 - rng.uniform(0.25, 0.5) * blurred)[..., None]
        sub = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = sub * (1 - alpha[..., None]) + colour
        truth.update({"corners": q.tolist(), "roll_deg": roll, "tilt_deg": tilt, "area_fraction": area, **info})
    else:
        truth.update({"corners": None, "roll_deg": None, "tilt_deg": None, "area_fraction": None,
                      "face": None, "colour": None, "emboss": False})
    # Brightness gradient and exposure.
    yy, xx = grid(Hh, W)
    a = rng.uniform(0, 2 * math.pi)
    t = xx * math.cos(a) + yy * math.sin(a)
    t = (t - t.min()) / (t.max() - t.min())
    amp, exposure = rng.uniform(0.1, 0.5), rng.uniform(0.85, 1.1)
    img *= (exposure * (1 - amp * t))[..., None]
    out = Image.fromarray(np.clip(np.round(img), 0, 255).astype(np.uint8))
    blur = rng.uniform(0, 1.5)
    if blur > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(blur))
    noise = rng.uniform(1, 4)
    arr = np.asarray(out, dtype=np.float64) + rng.normal(0, noise, (Hh, W, 3))
    out = Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))
    quality = int(rng.integers(70, 96))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=quality)
    truth.update({"shadow": shadow, "gradient_amplitude": amp, "blur_sigma": blur, "noise_sigma": noise,
                  "jpeg_quality": quality})
    return buf.getvalue(), truth


def work(args):
    seed, out = args
    jpg, truth = render(seed)
    with open(os.path.join(out, f"{seed}.jpg"), "wb") as fh:
        fh.write(jpg)
    with open(os.path.join(out, f"{seed}.json"), "w") as fh:
        json.dump(truth, fh)
    return seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--held-out", action="store_true", help="allow seeds >= 900001 (only after the frozen commit)")
    a = ap.parse_args()
    if a.last >= HELD_OUT_FIRST and not a.held_out:
        sys.exit(f"seeds >= {HELD_OUT_FIRST} are held out; pass --held-out only after the frozen commit")
    os.makedirs(a.out, exist_ok=True)
    jobs = [(s, a.out) for s in range(a.first, a.last + 1)]
    if a.workers <= 1:
        for j in jobs:
            work(j)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            for _ in ex.map(work, jobs, chunksize=4):
                pass
    print(f"rendered seeds {a.first}-{a.last} into {a.out}")


if __name__ == "__main__":
    main()
