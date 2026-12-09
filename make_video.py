#!/usr/bin/env python3
"""Astral Age: One Minute of Star Magic -- version 2.

Builds a ~40-second vertical MP4 pilot for an 80s New Age space-magic
fantasy series, entirely from original procedural artwork and original
synthesised sound. No borrowed assets of any kind.

Version 2 is a ground-up visual upgrade of the first entry: domain-
warped layered nebulae with dark dust lanes, a dense coloured starfield
with a Milky Way band, multi-pass bloom, angular-gradient chrome,
faceted crystals with inner cores, a redesigned hooded traveller
(pointed hood, flowing ribbon scarf, crescent staff, star-embroidered
cloak, strong two-tone rim light), a properly drawn star-whale, and
poster compositions that keep every subject clear of the frame edges.

Eight equal scenes are drawn with Pillow/NumPy, drifted slowly and
crossfaded with ffmpeg, and scored with a synth-pad soundtrack written
sample by sample in Python. Everything is deterministic (fixed seeds).

Usage:  python3 make_video.py
Output: video.mp4 next to this file (1080x1920, H.264 + AAC).
"""
import math
import os
import random
import subprocess
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
FONT_SERIF = "/usr/share/fonts/truetype/noto/NotoSerifDisplay-ExtraBold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_SANS_LIGHT = "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf"


# ---------------------------------------------------------------- colours
def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def mix3(c0, c1, c2, t):
    """Three-stop colour ramp; t is a float array in [0, 1]."""
    c0 = np.array(c0, float)[None, None, :]
    c1 = np.array(c1, float)[None, None, :]
    c2 = np.array(c2, float)[None, None, :]
    tt = t[:, :, None]
    lower = c0 + (c1 - c0) * (tt / 0.5)
    upper = c1 + (c2 - c1) * ((tt - 0.5) / 0.5)
    return np.where(tt < 0.5, lower, upper)


def vgrad(stops, w=W, h=H):
    """Vertical gradient through a list of (position, colour) stops."""
    ys = np.linspace(0, 1, h)
    arr = np.zeros((h, 3))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        seg = (ys >= p0) & (ys <= p1)
        t = (ys[seg] - p0) / max(1e-6, p1 - p0)
        for ch in range(3):
            arr[seg, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    arr[ys < stops[0][0]] = stops[0][1]
    arr[ys > stops[-1][0]] = stops[-1][1]
    return Image.fromarray(
        np.clip(np.repeat(arr[:, None, :], w, axis=1), 0, 255)
        .astype(np.uint8), "RGB")


def fbm(rng, w, h, octaves=(4, 8, 16, 32, 64)):
    """Fractal value noise in [0, 1]."""
    total = np.zeros((h, w), float)
    amp, norm = 1.0, 0.0
    for cells in octaves:
        small = rng.random((max(2, cells * h // w), cells))
        layer = np.array(
            Image.fromarray((small * 255).astype(np.uint8)).resize(
                (w, h), Image.BICUBIC), float) / 255.0
        total += layer * amp
        norm += amp
        amp *= 0.55
    total /= norm
    return (total - total.min()) / max(1e-6, total.max() - total.min())


def warped_fbm(rng, w, h, warp=130.0):
    """Fbm sampled through a low-frequency warp: swirled cloud shapes."""
    base = fbm(rng, w, h)
    wx = (fbm(rng, w, h, (3, 6, 12)) - 0.5) * 2 * warp
    wy = (fbm(rng, w, h, (3, 6, 12)) - 0.5) * 2 * warp
    yy, xx = np.mgrid[0:h, 0:w]
    sx = np.clip((xx + wx).astype(int), 0, w - 1)
    sy = np.clip((yy + wy).astype(int), 0, h - 1)
    return base[sy, sx]


def nebula(img, seed, colours, strength=0.9, horizon=1.0, dust=0.26):
    """Layered nebula: warped clouds, three-tone tint, dark dust lanes,
    bright cores. colours is a (deep, mid, bright) triple."""
    rng = np.random.default_rng(seed)
    base = np.array(img, float)
    clouds = warped_fbm(rng, W, H)
    density = np.clip((clouds - 0.30) / 0.70, 0, 1) ** 1.45
    fade = np.linspace(1, 0.25, H)[:, None] ** 0.5
    if horizon < 1.0:
        fade = fade * np.clip((horizon * H - np.arange(H)) / (0.22 * H),
                              0, 1)[:, None]
    tint = fbm(rng, W, H, octaves=(3, 6, 12, 24))
    colour = mix3(colours[0], colours[1], colours[2], tint)
    alpha = (density * fade * strength)[:, :, None]
    out = base * (1 - alpha) + colour * alpha
    # dark dust lanes carved through the clouds
    lanes = warped_fbm(rng, W, H, warp=90.0)
    lane = np.clip((lanes - 0.58) / 0.42, 0, 1) ** 2 * density * fade
    out *= (1 - dust * lane)[:, :, None]
    # hot cores where the cloud is densest
    core = np.clip((density - 0.55) / 0.45, 0, 1) ** 2 * fade
    out += core[:, :, None] * np.array([95, 80, 110], float)[None, None, :]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def radial_glow(img, cx, cy, r, colour, strength=0.55):
    """Soft additive radial light, airbrush style."""
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, r)
    fall = np.clip(1 - d, 0, 1) ** 2.2 * strength
    base = np.array(img, float)
    base += fall[:, :, None] * np.array(colour, float)[None, None, :]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")


def stars(img, seed, n=700, ymax=H, milky_way=False):
    """Coloured starfield: dust stars, mid stars, spiked bright stars."""
    rng = random.Random(seed)
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    tints = [(255, 255, 255), (190, 225, 255), (255, 226, 180),
             (255, 195, 235), (170, 255, 240)]
    if milky_way:
        # dense diagonal band of faint stars, upper-left to mid-right
        for _ in range(1500):
            t = rng.random()
            x = -80 + t * (W + 160)
            y = 240 + t * 780 + rng.gauss(0, 105)
            if 0 <= y < ymax:
                b = int(rng.uniform(28, 120))
                tint = rng.choice(tints)
                d.point((x, y), fill=tuple(int(c * b / 255) for c in tint))
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, ymax)
        r = rng.choice([0.8, 0.8, 1.1, 1.1, 1.6, 2.2, 2.2, 3.0])
        b = rng.uniform(0.35, 1.0)
        tint = tuple(int(c * b) for c in rng.choice(tints))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint)
        if r > 2.4:
            arm = rng.uniform(11, 19)
            d.line([x - arm, y, x + arm, y], fill=tint, width=1)
            d.line([x, y - arm, x, y + arm], fill=tint, width=1)
            d.line([x - arm * .45, y - arm * .45, x + arm * .45,
                    y + arm * .45], fill=tuple(int(c * .5) for c in tint),
                   width=1)
            d.line([x - arm * .45, y + arm * .45, x + arm * .45,
                    y - arm * .45], fill=tuple(int(c * .5) for c in tint),
                   width=1)
    return ImageChops.screen(img, layer)


def screen_draw(img, draw_fn, blur=0):
    """Draw on a black layer and screen-blend it (additive glow)."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    draw_fn(ImageDraw.Draw(layer, "RGBA"))
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return ImageChops.screen(img, layer)


def glow_dot(img, cx, cy, r, colour, strength=1.0):
    def draw(d):
        for i in range(12, 0, -1):
            rr = r * i / 3.4
            a = int(30 * strength * (13 - i) / 12)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                      fill=colour + (a,))
        d.ellipse([cx - r * .30, cy - r * .30, cx + r * .30, cy + r * .30],
                  fill=(255, 255, 255, 240))
    return screen_draw(img, draw, blur=6)


def sparkle(img, cx, cy, r, colour=(255, 255, 255), alpha=235):
    """Four-point star sparkle."""
    pts = [(cx, cy - r), (cx + r * .18, cy - r * .18), (cx + r, cy),
           (cx + r * .18, cy + r * .18), (cx, cy + r),
           (cx - r * .18, cy + r * .18), (cx - r, cy),
           (cx - r * .18, cy - r * .18)]
    return screen_draw(img, lambda d: d.polygon(
        pts, fill=colour + (alpha,)), blur=1)


def bloom(img, threshold=150, strength=0.6):
    """Two-pass bloom: tight halo plus wide airbrush glow."""
    arr = np.array(img, float)
    bright = np.clip((arr - threshold) / (255 - threshold), 0, 1) * arr
    layer = Image.fromarray(np.clip(bright, 0, 255).astype(np.uint8), "RGB")
    tight = layer.filter(ImageFilter.GaussianBlur(14))
    wide = layer.filter(ImageFilter.GaussianBlur(52))
    out = ImageChops.screen(img, tight.point(lambda v: int(v * strength)))
    out = ImageChops.screen(
        out, wide.point(lambda v: int(v * strength * 0.75)))
    return out


def grade(img):
    """Lift shadows, gentle saturation push: bright, postable frames."""
    arr = np.array(img, float) / 255.0
    arr = arr ** 0.90
    grey = arr.mean(axis=2, keepdims=True)
    arr = np.clip(grey + (arr - grey) * 1.14, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8), "RGB")


def chaikin(pts, iterations=3, closed=True):
    """Corner-cutting smoothing for organic outlines."""
    for _ in range(iterations):
        out = []
        pairs = list(zip(pts, pts[1:] + pts[:1])) if closed \
            else list(zip(pts, pts[1:]))
        if not closed:
            out.append(pts[0])
        for (x0, y0), (x1, y1) in pairs:
            out.append((x0 * .75 + x1 * .25, y0 * .75 + y1 * .25))
            out.append((x0 * .25 + x1 * .75, y0 * .25 + y1 * .75))
        if not closed:
            out.append(pts[-1])
        pts = out
    return pts


def gradient_polygon(img, pts, top, bot, alpha=255):
    """Polygon filled with a vertical gradient (never flat black)."""
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=alpha)
    ys = [p[1] for p in pts]
    y0, y1 = min(ys), max(ys)
    t = np.clip((np.arange(H) - y0) / max(1.0, y1 - y0), 0, 1)[:, None, None]
    grad = np.array(top, float)[None, None, :] * (1 - t) + \
        np.array(bot, float)[None, None, :] * t
    grad = np.repeat(grad, W, axis=1)
    img.paste(Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), "RGB"),
              (0, 0), mask)
    return img


def ridge(img, base_y, amp, top, bot, seed, rim=(150, 210, 255),
          rim_alpha=130, jag=30):
    """Layered silhouette ridge with gradient fill and a lit crest."""
    rng = random.Random(seed)
    crest = []
    x = -60
    while x < W + 60:
        crest.append((x, base_y + rng.uniform(-amp, amp)))
        x += rng.uniform(jag * .6, jag * 1.6)
    pts = crest + [(W + 60, H + 60), (-60, H + 60)]
    img = gradient_polygon(img, pts, top, bot)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(crest, fill=rim + (rim_alpha,), width=3)
    layer = layer.filter(ImageFilter.GaussianBlur(1.5))
    img.paste(layer, (0, 0), layer)
    return img


def mist(img, y, colour=(180, 220, 255), alpha=44, height=90):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse([-W * .3, y - height, W * 1.3, y + height],
                                  fill=colour + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(38))
    img.paste(layer, (0, 0), layer)
    return img


def light_rays(img, cx, cy, r, colour=(255, 220, 180), alpha=34, n=12,
               spin=0.0):
    """Alternating translucent god-rays from a point."""
    def draw(d):
        for k in range(n):
            a0 = spin + k * math.tau / n
            a1 = a0 + math.tau / n * 0.42
            d.polygon([(cx, cy),
                       (cx + r * math.cos(a0), cy + r * math.sin(a0)),
                       (cx + r * math.cos(a1), cy + r * math.sin(a1))],
                      fill=colour + (alpha,))
    return screen_draw(img, draw, blur=14)


def ribbon(img, pts, colour, width=16, alpha=120):
    """Flowing energy ribbon: blurred body with a white-hot core."""
    smooth = chaikin(pts, 3, closed=False)
    img = screen_draw(img, lambda d: d.line(
        smooth, fill=colour + (alpha,), width=width, joint="curve"),
        blur=12)
    img = screen_draw(img, lambda d: d.line(
        smooth, fill=(255, 255, 255, 190), width=max(2, width // 5),
        joint="curve"), blur=1)
    return img


# ---------------------------------------------------------------- shapes
CHROME_STOPS = [(38, 52, 96), (240, 248, 255), (110, 150, 205),
                (255, 226, 190), (52, 70, 120), (215, 235, 255),
                (38, 52, 96)]


def chrome_ring(img, cx, cy, rx, ry, width=30, glow=(90, 220, 255)):
    """Metallic ring shaded by angle, so the highlight travels around it."""
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                                 outline=255, width=width)
    yy, xx = np.mgrid[0:H, 0:W]
    ang = (np.arctan2((yy - cy) / max(1, ry), (xx - cx) / max(1, rx))
           / math.tau + 0.5) % 1.0
    grad = np.zeros((H, W, 3), float)
    n = len(CHROME_STOPS) - 1
    pos = ang * n
    idx = np.clip(pos.astype(int), 0, n - 1)
    frac = (pos - idx)[:, :, None]
    stops = np.array(CHROME_STOPS, float)
    grad = stops[idx] * (1 - frac) + stops[idx + 1] * frac
    img = screen_draw(img, lambda d: d.ellipse(
        [cx - rx, cy - ry, cx + rx, cy + ry], outline=glow + (95,),
        width=width + 40), blur=28)
    img.paste(Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), "RGB"),
              (0, 0), mask)
    d = ImageDraw.Draw(img, "RGBA")
    for rr in (width // 2, -width // 2):
        d.ellipse([cx - rx - rr, cy - ry - rr, cx + rx + rr, cy + ry + rr],
                  outline=(255, 255, 255, 150), width=3)
    return img


def sigil(img, cx, cy, r, colour=(120, 240, 255), alpha=215, spin=0.0):
    """Glowing spell sigil: rings, ticks, varied runes, triangles, nodes."""
    rng = random.Random(int(r) + int(cx))

    def draw(d):
        for rr, wd in [(r, 6), (r * .93, 2), (r * .84, 3), (r * .64, 5),
                       (r * .58, 2), (r * .32, 3)]:
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                      outline=colour + (alpha,), width=wd)
        for k in range(48):
            a = spin + k * math.tau / 48
            r1 = r * .84
            r2 = r * (0.925 if k % 4 == 0 else 0.885)
            d.line([cx + r1 * math.cos(a), cy + r1 * math.sin(a),
                    cx + r2 * math.cos(a), cy + r2 * math.sin(a)],
                   fill=colour + (alpha,), width=3)
        for k in range(16):  # rune glyphs, each a little different
            a = spin + k * math.tau / 16 + 0.10
            x, y = cx + r * .735 * math.cos(a), cy + r * .735 * math.sin(a)
            s = r * .040
            kind = k % 4
            if kind == 0:
                d.line([x - s, y + s, x, y - s, x + s, y + s],
                       fill=colour + (alpha,), width=3)
                d.line([x - s * .6, y + s * .25, x + s * .6, y + s * .25],
                       fill=colour + (alpha,), width=2)
            elif kind == 1:
                d.line([x, y - s, x, y + s], fill=colour + (alpha,), width=3)
                d.line([x, y - s, x + s, y - s * .2],
                       fill=colour + (alpha,), width=3)
                d.line([x, y, x + s, y + s * .8],
                       fill=colour + (alpha,), width=3)
            elif kind == 2:
                d.ellipse([x - s * .7, y - s * .7, x + s * .7, y + s * .7],
                          outline=colour + (alpha,), width=3)
                d.ellipse([x - 2, y - 2, x + 2, y + 2],
                          fill=(255, 255, 255, alpha))
            else:
                d.line([x - s, y - s, x + s, y + s],
                       fill=colour + (alpha,), width=3)
                d.line([x + s, y - s, x - s, y + s],
                       fill=colour + (alpha,), width=3)
        for flip in (1, -1):  # opposed triangles
            pts = [(cx + r * .64 * math.cos(spin - math.pi / 2 * flip
                                             + k * math.tau / 3),
                    cy + r * .64 * math.sin(spin - math.pi / 2 * flip
                                            + k * math.tau / 3))
                   for k in range(3)]
            d.line(pts + [pts[0]], fill=colour + (alpha,), width=4)
        hexpts = [(cx + r * .32 * math.cos(spin + k * math.tau / 6),
                   cy + r * .32 * math.sin(spin + k * math.tau / 6))
                  for k in range(6)]
        d.line(hexpts + [hexpts[0]], fill=colour + (alpha,), width=3)
        for k in range(12):  # orbiting nodes
            a = spin * 1.7 + k * math.tau / 12
            x, y = cx + r * .58 * math.cos(a), cy + r * .58 * math.sin(a)
            d.ellipse([x - 6, y - 6, x + 6, y + 6],
                      fill=(255, 255, 255, alpha))
        for _ in range(26):  # drifting motes inside the circle
            a, rr = rng.uniform(0, math.tau), r * math.sqrt(rng.random()) * .9
            x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
            d.ellipse([x - 3, y - 3, x + 3, y + 3],
                      fill=colour + (int(alpha * .7),))

    img = screen_draw(img, draw, blur=11)
    img = screen_draw(img, draw, blur=0)
    return img


def crystal(img, cx, base_y, height, width, hue=(110, 230, 255), lean=0.0,
            seed=0):
    """Faceted crystal: shaded faces, glowing inner core, vein lines,
    satellite shards at the base and a pool of light beneath."""
    rng = random.Random(seed + int(cx))
    tip = (cx + lean, base_y - height)
    left = (cx - width / 2, base_y)
    right = (cx + width / 2, base_y)
    mid_l = (cx - width * .31, base_y - height * .60)
    mid_r = (cx + width * .31, base_y - height * .60)
    centre = (cx + lean * .35, base_y - height * .42)
    dark = tuple(int(c * .30) for c in hue)
    mid = tuple(int(c * .58) for c in hue)
    lite = tuple(min(255, int(c * 1.02) + 55) for c in hue)
    pale = tuple(min(255, int(c * .55) + 130) for c in hue)
    # pool of light at the base
    img = screen_draw(img, lambda d: d.ellipse(
        [cx - width * 1.15, base_y - height * .07,
         cx + width * 1.15, base_y + height * .07], fill=hue + (66,)),
        blur=26)
    img = screen_draw(img, lambda d: d.polygon(
        [left, mid_l, tip, mid_r, right], fill=hue + (78,)), blur=34)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon([left, mid_l, centre], fill=dark + (242,))
    d.polygon([mid_l, tip, centre], fill=mid + (242,))
    d.polygon([tip, mid_r, centre], fill=lite + (242,))
    d.polygon([mid_r, right, centre], fill=mid + (242,))
    d.polygon([left, centre, right], fill=dark + (242,))
    # glowing inner core
    core = [(cx + lean * .8, base_y - height * .82),
            (cx + width * .13, base_y - height * .40),
            (cx, base_y - height * .10),
            (cx - width * .13, base_y - height * .40)]
    d.polygon(core, fill=pale + (150,))
    # vein lines
    for _ in range(4):
        t = rng.uniform(.15, .8)
        x0 = cx + lean * t + rng.uniform(-width * .12, width * .12)
        y0 = base_y - height * t
        d.line([x0, y0, x0 + rng.uniform(-width * .16, width * .16),
                y0 + height * rng.uniform(.12, .3)],
               fill=(255, 255, 255, 110), width=2)
    for a, b in [(left, mid_l), (mid_l, tip), (tip, mid_r), (mid_r, right),
                 (tip, centre), (mid_l, centre), (mid_r, centre)]:
        d.line([a, b], fill=(255, 255, 255, 185), width=3)
    img.paste(layer, (0, 0), layer)
    # satellite shards
    for dx, hs in [(-0.62, 0.30), (0.58, 0.22)]:
        sx = cx + dx * width
        img = crystal_shard(img, sx, base_y + 6, height * hs, width * .34,
                            hue, lean=dx * width * .3)
    img = sparkle(img, tip[0], tip[1] + 6, min(34, width * .30),
                  colour=(255, 255, 255), alpha=200)
    return img


def crystal_shard(img, cx, base_y, height, width, hue, lean=0.0):
    tip = (cx + lean, base_y - height)
    left = (cx - width / 2, base_y)
    right = (cx + width / 2, base_y)
    mid = (cx + lean * .3, base_y - height * .45)
    dark = tuple(int(c * .34) for c in hue)
    lite = tuple(min(255, int(c * 1.0) + 45) for c in hue)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon([left, tip, mid], fill=dark + (240,))
    d.polygon([tip, right, mid], fill=lite + (240,))
    d.line([left, tip, right], fill=(255, 255, 255, 170), width=2)
    img.paste(layer, (0, 0), layer)
    return img


def planet(img, cx, cy, r, palette, ring=True, seed=7, ring_tilt=0.30):
    """Banded planet: warped bands, soft terminator, atmosphere rim,
    and a multi-band ring split correctly behind/in front of the disc."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    warp = (fbm(rng, W, H, (5, 10, 20)) - 0.5) * r * 0.55
    bands = 0.5 + 0.5 * np.sin((yy - cy + warp) / r * 6.4)
    bands = np.clip(bands * 1.15 - 0.07, 0, 1)
    colour = mix3(palette[0], palette[1], palette[2], bands)
    # a bright storm oval
    storm = np.exp(-(((xx - cx - r * .34) / (r * .30)) ** 2 +
                     ((yy - cy + r * .22) / (r * .17)) ** 2))
    colour += storm[:, :, None] * np.array([70, 40, 55], float)[None, None, :]
    light = np.clip(1.22 - ((xx - cx) * .62 + (yy - cy) * .38) / r, .16, 1.25)
    shaded = colour * light[:, :, None]
    # atmosphere halo behind everything
    img = radial_glow(img, cx, cy, r * 1.65, palette[2], strength=0.30)

    def ring_arcs(front):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        bands_r = [(1.62, 26, (255, 205, 235, 205)),
                   (1.50, 15, (170, 235, 255, 190)),
                   (1.40, 9, (255, 240, 205, 175)),
                   (1.30, 6, (200, 190, 255, 150))]
        for scale, wd, col in bands_r:
            rx, ry = r * scale, r * scale * ring_tilt
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                      outline=col, width=max(3, int(wd * r / 270)))
        mask = Image.new("L", (W, H), 0)
        md = ImageDraw.Draw(mask)
        if front:
            md.rectangle([0, cy, W, H], fill=255)
        else:
            md.rectangle([0, 0, W, cy], fill=255)
        layer.putalpha(ImageChops.multiply(layer.split()[3], mask))
        return layer

    if ring:
        back = ring_arcs(False).filter(ImageFilter.GaussianBlur(1.2))
        img.paste(back, (0, 0), back)
    base = np.array(img, float)
    base[inside] = shaded[inside]
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    # lit atmosphere rim on the sunward side
    img = screen_draw(img, lambda d: d.arc(
        [cx - r, cy - r, cx + r, cy + r], start=95, end=285,
        fill=palette[2] + (200,), width=7), blur=5)
    img = screen_draw(img, lambda d: d.arc(
        [cx - r, cy - r, cx + r, cy + r], start=110, end=270,
        fill=(255, 255, 255, 170), width=3), blur=1)
    if ring:
        front = ring_arcs(True).filter(ImageFilter.GaussianBlur(1.0))
        img.paste(front, (0, 0), front)
        # ring shadow band across the disc
        shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).ellipse(
            [cx - r * 1.02, cy - r * .16, cx + r * 1.02, cy + r * .30],
            outline=(10, 16, 48, 90), width=int(r * .10))
        disc = Image.fromarray((inside * 255).astype(np.uint8), "L")
        shadow.putalpha(ImageChops.multiply(shadow.split()[3], disc))
        img.paste(shadow, (0, 0), shadow)
    return img


def floating_island(img, cx, top_y, width, seed=5, crystal_hue=(140, 240, 255)):
    """Rock island hanging in the sky, crystal-crowned, glowing beneath."""
    rng = random.Random(seed)
    hw = width / 2
    top = [(cx - hw, top_y + 20), (cx - hw * .62, top_y - 4),
           (cx, top_y - 16), (cx + hw * .62, top_y - 4),
           (cx + hw, top_y + 20)]
    rock = top + [(cx + hw * .66, top_y + width * .30),
                  (cx + hw * .26, top_y + width * .58),
                  (cx - hw * .04, top_y + width * .84),
                  (cx - hw * .40, top_y + width * .52),
                  (cx - hw * .74, top_y + width * .27)]
    img = radial_glow(img, cx, top_y + width * .55, width * .85,
                      (110, 180, 255), strength=0.20)
    img = gradient_polygon(img, chaikin(rock, 1), (98, 88, 168),
                           (32, 28, 82))
    # shaded and lit facets so the rock reads as carved stone
    img = gradient_polygon(
        img, [(cx - hw * .74, top_y + width * .27),
              (cx - hw * .1, top_y + 2), (cx - hw * .04, top_y + width * .84),
              (cx - hw * .40, top_y + width * .52)],
        (70, 62, 138), (24, 22, 66))
    img = gradient_polygon(
        img, [(cx + hw * .66, top_y + width * .30),
              (cx + hw * .3, top_y), (cx - hw * .04, top_y + width * .84),
              (cx + hw * .26, top_y + width * .58)],
        (128, 116, 196), (44, 38, 100))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for fx in (-0.55, -0.2, 0.18, 0.55):
        d.line([cx + fx * hw, top_y + 6,
                cx + fx * hw * .35, top_y + width * rng.uniform(.4, .68)],
               fill=(185, 220, 255, 120), width=3)
    d.line(chaikin(top, 2, closed=False), fill=(205, 246, 255, 235),
           width=5)
    img.paste(layer, (0, 0), layer)
    img = crystal(img, cx + hw * .46, top_y + 6, width * .32, width * .14,
                  hue=crystal_hue, lean=12, seed=seed)
    img = crystal_shard(img, cx - hw * .52, top_y + 10, width * .20,
                        width * .10, crystal_hue, lean=-9)
    # hanging shards under the island
    for fx, hs in [(-0.3, 0.16), (0.05, 0.22), (0.34, 0.13)]:
        x = cx + fx * hw
        y = top_y + width * .52
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(
            [(x - 13, y), (x + 13, y), (x, y + width * hs)],
            fill=crystal_hue + (215,))
        img.paste(layer, (0, 0), layer)
    return img


# ---------------------------------------------------------------- traveller
def _traveller_layer(height, back=False, flip=False,
                     cloak=(56, 42, 118), trim=(255, 122, 216),
                     gold=(255, 205, 120), crystal_colour=(140, 245, 255)):
    """The hooded traveller, supersampled. Pointed hood, layered mantle,
    magenta sash, flowing ribbon scarf, star-embroidered cloak and a
    crescent staff. Returns an RGBA layer `height` px tall."""
    SS = 3
    w = int(height * 1.08)
    img = Image.new("RGBA", (w * SS, height * SS), (0, 0, 0, 0))
    u = height * SS / 100.0
    cx = w * SS / 2
    side = -1 if flip else 1
    rng = random.Random(99)

    def P(x, y):
        return (cx + side * x * u, y * u)

    def grad_fill(pts, top, bot):
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        ys = [p[1] for p in pts]
        y0, y1 = min(ys), max(ys)
        t = np.clip((np.arange(img.size[1]) - y0) / max(1.0, y1 - y0),
                    0, 1)[:, None, None]
        grad = np.array(top + (255,), float)[None, None, :] * (1 - t) + \
            np.array(bot + (255,), float)[None, None, :] * t
        grad = np.repeat(grad, img.size[0], axis=1)
        img.paste(Image.fromarray(grad.astype(np.uint8), "RGBA"),
                  (0, 0), mask)

    # flowing ribbon scarf, drooping and curling away from the staff
    ribbon_pts = [P(-8, 30), P(-18, 35), P(-30, 49), P(-38, 67),
                  P(-28, 68), P(-17, 54), P(-9, 44), P(-6, 37)]
    grad_fill(chaikin(ribbon_pts, 2), (226, 80, 178), (128, 34, 130))
    d = ImageDraw.Draw(img)
    d.line(chaikin(ribbon_pts, 2) + [chaikin(ribbon_pts, 2)[0]],
           fill=(255, 190, 235, 200), width=max(2, int(0.55 * u)))

    # cloak: wide shoulders sweeping to a wavy, wind-lifted hem
    cloak_pts = [P(-15, 27), P(-20, 44), P(-26, 66), P(-33, 90),
                 P(-35, 99), P(-22, 94), P(-11, 100), P(0, 95),
                 P(11, 100), P(22, 94), P(34, 99), P(31, 88),
                 P(25, 64), P(19, 43), P(15, 27), P(0, 22)]
    cloak_smooth = chaikin(cloak_pts, 2)
    grad_fill(cloak_smooth, cloak, (13, 10, 42))
    d = ImageDraw.Draw(img)
    # fold shading: dark valleys and lit ridges
    for fx, col, wd in [(-22, (10, 8, 34, 130), 2.6), (-12, (165, 185, 255, 95), 1.1),
                        (-3, (10, 8, 34, 110), 2.2), (6, (175, 200, 255, 105), 1.2),
                        (15, (10, 8, 34, 120), 2.4), (24, (150, 175, 255, 70), 1.0)]:
        pts = [P(fx * (0.55 + 0.55 * t), 36 + 60 * t)
               for t in np.linspace(0, 1, 12)]
        d.line(chaikin(pts, 2, closed=False), fill=col,
               width=max(2, int(wd * u)))
    # star embroidery + a stitched constellation on the cloak
    const = [P(-16, 74), P(-8, 66), P(2, 72), P(10, 62), P(17, 70)]
    d.line(const, fill=(170, 235, 255, 150), width=max(1, int(0.4 * u)))
    for x, y in const:
        r = 1.15 * u
        d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 250, 255, 235))
    for _ in range(46):
        t = rng.random()
        x = rng.uniform(-1, 1) * (13 + 19 * t)
        px, py = P(x, 40 + 56 * t)
        r = rng.uniform(0.35, 0.8) * u
        d.ellipse([px - r, py - r, px + r, py + r],
                  fill=(200, 230, 255, rng.randint(90, 200)))
    # hem trim
    hem = [P(-35, 99), P(-22, 94), P(-11, 100), P(0, 95), P(11, 100),
           P(22, 94), P(34, 99)]
    d.line(chaikin(hem, 2, closed=False), fill=trim + (215,),
           width=max(2, int(0.8 * u)))

    # layered shoulder mantle with pointed points
    mantle = [P(-23, 33), P(-14, 21), P(0, 17), P(14, 21), P(23, 33),
              P(16, 43), P(8, 38), P(0, 46), P(-8, 38), P(-16, 43)]
    grad_fill(chaikin(mantle, 1), tuple(min(255, c + 42) for c in cloak),
              tuple(int(c * .55) for c in cloak))
    d = ImageDraw.Draw(img)
    d.line(chaikin(mantle, 1) + [chaikin(mantle, 1)[0]],
           fill=gold + (225,), width=max(2, int(0.7 * u)))

    if not back:
        # diagonal sash with a gold edge and a gem brooch
        sash = [P(-15, 40), P(14, 57), P(14, 66), P(-15, 49)]
        grad_fill(sash, (255, 96, 196), (176, 38, 150))
        d = ImageDraw.Draw(img)
        d.line([P(-15, 40), P(14, 57)], fill=gold + (235,),
               width=max(2, int(0.8 * u)))
        bx, by = P(-3, 47)
        r = 3.6 * u
        d.ellipse([bx - r, by - r, bx + r, by + r], fill=gold + (255,))
        r2 = 2.3 * u
        d.polygon([(bx, by - r2), (bx + r2 * .75, by), (bx, by + r2),
                   (bx - r2 * .75, by)], fill=crystal_colour + (255,))
        d.polygon([(bx, by - r2), (bx + r2 * .75, by), (bx, by)],
                   fill=(255, 255, 255, 240))
        # belt with hanging charms
        d.line([P(-17, 68), P(17, 68)], fill=gold + (200,),
               width=max(2, int(0.9 * u)))
        for fx in (-10, 0, 10):
            x, y = P(fx, 71.5)
            r = 1.5 * u
            d.polygon([(x, y - r), (x + r * .7, y), (x, y + r),
                       (x - r * .7, y)], fill=crystal_colour + (235,))

    # pointed hood
    hood = [P(-4, 0.5), P(8, 3), P(16, 12), P(17.5, 25), P(10, 34),
            P(-10, 34), P(-17.5, 25), P(-16, 11), P(-11, 4)]
    hood_smooth = chaikin(hood, 3)
    grad_fill(hood_smooth, tuple(min(255, c + 58) for c in cloak),
              tuple(int(c * .6) for c in cloak))
    d = ImageDraw.Draw(img)
    d.line(hood_smooth + [hood_smooth[0]], fill=(185, 230, 255, 215),
           width=max(2, int(0.75 * u)))
    # hood fold seams
    for fx in (-11, 11):
        pts = [P(fx * (0.4 + 0.6 * t), 4 + 27 * t)
               for t in np.linspace(0, 1, 8)]
        d.line(chaikin(pts, 2, closed=False), fill=(150, 180, 250, 110),
               width=max(1, int(0.55 * u)))
    if back:
        # sigil clasp between the shoulder blades
        bx, by = P(0, 38)
        r = 4.6 * u
        d.ellipse([bx - r, by - r, bx + r, by + r],
                  outline=crystal_colour + (240,),
                  width=max(2, int(0.7 * u)))
        tri = [(bx + r * .72 * math.cos(-math.pi / 2 + k * math.tau / 3),
                by + r * .72 * math.sin(-math.pi / 2 + k * math.tau / 3))
               for k in range(3)]
        d.line(tri + [tri[0]], fill=crystal_colour + (240,),
               width=max(1, int(0.5 * u)))
        d.ellipse([bx - 1.1 * u, by - 1.1 * u, bx + 1.1 * u, by + 1.1 * u],
                  fill=(255, 255, 255, 255))
    else:
        # shadowed face: deep blue void, glowing almond eyes, forehead star
        for i in range(6, 0, -1):
            t = i / 6
            col = lerp((16, 18, 58), (3, 3, 14), t)
            d.ellipse([cx - 11.5 * u * t, (5.5 + 11 * (1 - t)) * u,
                       cx + 11.5 * u * t, (30.5 - 11 * (1 - t)) * u],
                      fill=col + (255,))
        d.arc([cx - 11.5 * u, 5.5 * u, cx + 11.5 * u, 30.5 * u],
              start=185, end=355, fill=trim + (190,),
              width=max(2, int(0.8 * u)))
        for ex in (-4.8, 4.8):
            x, y = P(ex, 17.5)
            d.ellipse([x - 2.5 * u, y - 1.5 * u, x + 2.5 * u, y + 1.5 * u],
                      fill=crystal_colour + (90,))
            d.ellipse([x - 1.9 * u, y - 1.05 * u, x + 1.9 * u, y + 1.05 * u],
                      fill=crystal_colour + (255,))
            d.ellipse([x - .75 * u, y - .5 * u, x + .75 * u, y + .5 * u],
                      fill=(255, 255, 255, 255))
        sx, sy = P(0, 10.5)
        r = 1.7 * u
        d.polygon([(sx, sy - r), (sx + r * .3, sy - r * .3),
                   (sx + r, sy), (sx + r * .3, sy + r * .3),
                   (sx, sy + r), (sx - r * .3, sy + r * .3),
                   (sx - r, sy), (sx - r * .3, sy - r * .3)],
                  fill=gold + (255,))

    # sleeve reaching out to the staff, gloved hand gripping it
    sleeve = [P(13, 35), P(27, 45), P(28.5, 54), P(14, 48)]
    grad_fill(chaikin(sleeve, 1), tuple(min(255, c + 30) for c in cloak),
              tuple(int(c * .5) for c in cloak))
    d = ImageDraw.Draw(img)
    d.line([P(27, 45), P(28.5, 54)], fill=gold + (220,),
           width=max(2, int(0.8 * u)))

    # crescent staff with a crystal cradled in the crescent
    sx = cx + side * 30 * u
    d.line([sx, 13 * u, sx + side * 2.5 * u, 100 * u],
           fill=(64, 48, 96, 255), width=max(3, int(1.9 * u)))
    d.line([sx - side * .8 * u, 13 * u, sx + side * 1.7 * u, 100 * u],
           fill=(205, 225, 255, 185), width=max(1, int(0.6 * u)))
    for fy in (30, 62, 84):  # gold bands on the shaft
        x = sx + side * 2.5 * u * (fy - 13) / 87
        d.line([x - 1.3 * u, fy * u, x + 1.3 * u, fy * u],
               fill=gold + (235,), width=max(2, int(0.9 * u)))
    hx, hy = P(29.2, 49.5)
    d.ellipse([hx - 2.6 * u, hy - 2.6 * u, hx + 2.6 * u, hy + 2.6 * u],
              fill=(38, 30, 78, 255), outline=gold + (220,),
              width=max(1, int(0.5 * u)))
    # crescent moon (disc minus offset disc)
    ccx, ccy, cr = sx, 7.5 * u, 7.6 * u
    crescent = Image.new("L", img.size, 0)
    cd = ImageDraw.Draw(crescent)
    cd.ellipse([ccx - cr, ccy - cr, ccx + cr, ccy + cr], fill=255)
    cd.ellipse([ccx - cr + side * 3.6 * u, ccy - cr - 1.6 * u,
                ccx + cr + side * 3.6 * u, ccy + cr - 1.6 * u], fill=0)
    gold_layer = Image.new("RGBA", img.size, gold + (255,))
    img.paste(gold_layer, (0, 0), crescent)
    d = ImageDraw.Draw(img)
    # crystal in the crescent's cradle
    gx, gy = ccx + side * 1.2 * u, ccy - 0.6 * u
    gem = [(gx, gy - 5.6 * u), (gx + 3.6 * u, gy), (gx, gy + 5.6 * u),
           (gx - 3.6 * u, gy)]
    d.polygon(gem, fill=crystal_colour + (255,))
    d.polygon([gem[0], gem[1], (gx, gy)], fill=(255, 255, 255, 245))
    d.polygon([gem[3], gem[2], (gx, gy)],
              fill=tuple(int(c * .55) for c in crystal_colour) + (255,))
    d.line(gem + [gem[0]], fill=(255, 255, 255, 255),
           width=max(2, int(0.55 * u)))
    for ang in (0.3, 1.4, 2.5, 3.7, 4.9, 5.8):
        d.line([gx + 5.2 * u * math.cos(ang), gy + 5.2 * u * math.sin(ang),
                gx + 8.6 * u * math.cos(ang), gy + 8.6 * u * math.sin(ang)],
               fill=crystal_colour + (220,), width=max(2, int(0.65 * u)))
    return img.resize((w, height), Image.LANCZOS)


def traveller(img, cx, base_y, height, back=False, flip=False,
              glow=(120, 230, 255), **kw):
    """Paste the traveller with a halo, ground shadow and rim light."""
    layer = _traveller_layer(height, back=back, flip=flip, **kw)
    # halo behind the figure so the silhouette separates from the sky
    img = radial_glow(img, cx, base_y - height * .52, height * .72,
                      (120, 150, 255), strength=0.20)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse(
        [cx - height * .34, base_y - height * .035,
         cx + height * .34, base_y + height * .035], fill=(0, 0, 0, 150))
    sh = sh.filter(ImageFilter.GaussianBlur(14))
    img.paste(sh, (0, 0), sh)
    alpha = layer.split()[3]
    for dx, colour in [(-6, (70, 225, 255)), (6, (255, 95, 215))]:
        rim = Image.new("RGBA", layer.size, colour + (0,))
        rim.putalpha(alpha.point(lambda a: int(a * 0.9)))
        rim = rim.filter(ImageFilter.GaussianBlur(3))
        img.paste(rim, (int(cx - layer.size[0] / 2) + dx,
                        int(base_y - height)), rim)
    img.paste(layer, (int(cx - layer.size[0] / 2), int(base_y - height)),
              layer)
    side = -1 if flip else 1
    gx = cx + side * height * .30
    gy = base_y - height + height * .068
    img = glow_dot(img, gx, gy, height * .085, glow, strength=0.95)
    return img


# ---------------------------------------------------------------- whale
def star_whale(img, cx=540, cy=660, scale=1.0, seed=63):
    """A chrome-bellied star-whale swimming the nebula, whole in frame:
    rounded head, crescent tail fluke, swept fin, throat pleats,
    constellation spots and a trail of star-dust."""
    SS = 2
    layer = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    rng = random.Random(seed)

    def T(x, y):
        return ((cx + (x - 540) * scale) * SS, (cy + (y - 660) * scale) * SS)

    # body outline, head at right (x~965), tail stock at left (x~235)
    top = [(235, 610), (330, 540), (470, 478), (630, 452), (790, 470),
           (900, 528), (962, 612), (958, 700)]
    bottom = [(900, 782), (770, 838), (610, 856), (460, 832),
              (345, 772), (262, 700), (235, 652)]
    body = chaikin([T(x, y) for x, y in top + bottom], 3)
    mask = Image.new("L", layer.size, 0)
    ImageDraw.Draw(mask).polygon(body, fill=255)
    # vertical gradient: deep violet back to pale chrome belly
    t = np.clip((np.arange(H * SS) / SS - (cy - 230 * scale))
                / (470 * scale), 0, 1)[:, None, None]
    grad = mix3((48, 66, 172), (96, 138, 222), (214, 242, 252),
                np.repeat(t, W * SS, axis=1)[:, :, 0])
    layer.paste(Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8),
                                "RGB").convert("RGBA"), (0, 0), mask)
    # cylindrical shading over the flat gradient: the head and tail
    # ends fall into violet shadow while a soft sheen runs along the
    # belly, so the body reads round instead of cut-out flat
    xs = (np.arange(W * SS) / SS - cx) / (430 * scale)
    ys = (np.arange(H * SS) / SS - cy) / (215 * scale)
    ends = np.clip((np.abs(xs)[None, :] - 0.52) / 0.48, 0, 1) ** 2
    shade = Image.new("RGBA", layer.size, (26, 24, 92, 0))
    shade.putalpha(ImageChops.multiply(mask, Image.fromarray(
        np.repeat((ends * 105).astype(np.uint8), H * SS, axis=0), "L")))
    layer.alpha_composite(shade)
    sheen = np.exp(-((ys[:, None] - 0.42) / 0.34) ** 2) \
        * np.exp(-(xs[None, :] / 0.78) ** 2)
    belly = Image.new("RGBA", layer.size, (226, 248, 255, 0))
    belly.putalpha(ImageChops.multiply(mask, Image.fromarray(
        np.clip(sheen * 62, 0, 255).astype(np.uint8), "L")))
    layer.alpha_composite(belly)
    d = ImageDraw.Draw(layer)
    # crescent tail fluke with a centre notch
    fluke = [T(258, 598), T(150, 492), T(96, 478), T(138, 596),
             T(118, 716), T(176, 742), T(262, 676), T(238, 634)]
    d.polygon(chaikin(fluke, 2), fill=(92, 122, 214, 252))
    d.line(chaikin(fluke, 2) + [chaikin(fluke, 2)[0]],
           fill=(150, 225, 255, 200), width=3 * SS)
    # dorsal ridge fin
    dorsal = [T(430, 492), T(505, 420), T(560, 472), T(492, 500)]
    d.polygon(chaikin(dorsal, 2), fill=(84, 110, 202, 250))
    d.line(chaikin(dorsal, 2) + [chaikin(dorsal, 2)[0]],
           fill=(150, 225, 255, 180), width=3 * SS)
    # long swept pectoral fin
    fin = [T(700, 800), T(520, 1010), T(468, 1036), T(560, 838),
           T(648, 768)]
    d.polygon(chaikin(fin, 2), fill=(78, 104, 196, 252))
    d.line(chaikin(fin, 2) + [chaikin(fin, 2)[0]],
           fill=(255, 150, 225, 190), width=3 * SS)
    # fin rays fanning from the shoulder, so the fin is not a flat slab
    for tip in [(560, 958), (528, 1002), (492, 1024)]:
        ray = [T(664, 792), T((664 + tip[0]) / 2 - 18,
                              (792 + tip[1]) / 2), T(*tip)]
        d.line(chaikin(ray, 2, closed=False),
               fill=(168, 214, 250, 120), width=3 * SS)
    # throat pleats: chrome arcs under the head
    for k in range(6):
        x0 = 640 + k * 46
        pts = [T(x0 + 26 * math.sin(s * math.pi), 742 + 92 * s - k * 7)
               for s in np.linspace(0, 1, 14)]
        d.line(pts, fill=(225, 246, 255, 165 - k * 14), width=4 * SS)
    # belly stripes flowing toward the tail
    for k in range(5):
        pts = []
        for s in np.linspace(0, 1, 24):
            x = 880 - 600 * s
            y = 760 - 118 * s + 34 * math.sin(s * math.pi) + k * 17 \
                - 60 * s * s
            pts.append(T(x, y))
        d.line(pts, fill=(200, 238, 255, 120 - k * 16), width=4 * SS)
    # constellation spots on the flank
    spots = []
    for _ in range(42):
        s = rng.uniform(0.04, 0.96)
        x = 270 + 660 * s
        y = 600 - 95 * math.sin(s * math.pi) + rng.uniform(-58, 66)
        spots.append((x, y))
        px, py = T(x, y)
        r = rng.uniform(3, 8) * SS * scale
        d.ellipse([px - r, py - r, px + r, py + r],
                  fill=(185, 246, 255, 225))
    for a, b in zip(spots[::7], spots[1::7]):
        d.line([T(*a), T(*b)], fill=(170, 230, 255, 110), width=2 * SS)
    # mouth curve and a kind, bright eye
    mouth = [T(958, 706), T(892, 744), T(812, 756)]
    d.line(chaikin(mouth, 2, closed=False), fill=(24, 30, 84, 230),
           width=5 * SS)
    ex, ey = T(862, 626)
    # a smaller, deep-set eye with a soft lid line: kind, not cartoon
    r = 18 * SS * scale
    d.ellipse([ex - r, ey - r, ex + r, ey + r], fill=(238, 250, 255, 255))
    r2 = 9.5 * SS * scale
    d.ellipse([ex - r2 + 3 * SS, ey - r2, ex + r2 + 3 * SS, ey + r2],
              fill=(22, 32, 96, 255))
    r3 = 3.6 * SS * scale
    d.ellipse([ex - r3 + 6 * SS, ey - r3 - 4 * SS,
               ex + r3 + 6 * SS, ey + r3 - 4 * SS],
              fill=(255, 255, 255, 255))
    lid = [T(862 + 24 * math.cos(a), 626 + 21 * math.sin(a))
           for a in np.linspace(math.pi * 1.08, math.pi * 1.92, 16)]
    d.line(lid, fill=(30, 40, 110, 190), width=3 * SS)
    # rim light along the back, magenta bounce under the belly
    d.line(chaikin([T(x, y) for x, y in top], 3, closed=False),
           fill=(165, 240, 255, 235), width=5 * SS)
    d.line(chaikin([T(x, y) for x, y in bottom], 3, closed=False),
           fill=(255, 140, 220, 175), width=4 * SS)
    layer = layer.resize((W, H), Image.LANCZOS)
    img = radial_glow(img, cx, cy, 560 * scale, (90, 140, 255),
                      strength=0.22)
    img.paste(layer, (0, 0), layer)
    # star-dust trail streaming from the tail
    for _ in range(70):
        s = rng.random() ** 1.6
        x = cx - 400 * scale - s * 330 * scale + rng.gauss(0, 26)
        y = cy - 30 * scale + s * 190 * scale + rng.gauss(0, 44)
        if 16 < x < W - 16 and 16 < y < H - 16:
            img = glow_dot(img, x, y, rng.uniform(4, 11),
                           (170, 235, 255), strength=0.5)
    img = glow_dot(img, cx + 322 * scale, cy - 34 * scale, 30,
                   (200, 248, 255), strength=0.75)
    return img


# ---------------------------------------------------------------- text
def chrome_text(img, text, cy, size, tracking=7, sub=None, sub_size=42):
    """Airbrushed chrome title, auto-fitted, with magenta under-glow
    and a letter-spaced subtitle flanked by rules.

    build() drifts every scene on a 1.1x upscale, centre-cropped to
    the frame, which eats 54 output pixels from each side. The fit
    below therefore keeps a wider margin in the source still, so at
    least 7% of the finished frame's width stays clear on both sides
    of the title (the dark outline included) instead of the letters
    nearly touching the edges."""
    safe_source = (0.07 * W + 54) / 1.1
    while size > 40:
        font = ImageFont.truetype(FONT_SERIF, size)
        widths = [font.getlength(ch) for ch in text]
        total = sum(widths) + tracking * (len(text) - 1)
        if total <= W - 2 * safe_source:
            break
        size -= 6
    # soft dark veil behind the title so the chrome always reads
    veil_alpha = np.clip(1 - np.arange(H) / (cy + size * 1.9), 0, 1) ** 1.5
    veil = Image.new("RGBA", (W, H), (8, 6, 36, 0))
    veil.putalpha(Image.fromarray(
        np.repeat((veil_alpha * 165).astype(np.uint8)[:, None], W, axis=1),
        "L"))
    img.paste(veil, (0, 0), veil)
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    x = (W - total) / 2
    for ch, wd in zip(text, widths):
        md.text((x, cy), ch, font=font, fill=255, anchor="lm")
        x += wd + tracking
    stops = [(255, 255, 255), (208, 242, 255), (146, 196, 248),
             (255, 216, 246), (198, 158, 238), (255, 255, 255)]
    grad = np.zeros((H, W, 3), float)
    y0, y1 = cy - size * .60, cy + size * .60
    ys = np.clip((np.arange(H) - y0) / max(1, y1 - y0), 0, 1)
    for i in range(len(stops) - 1):
        seg = (ys >= i / (len(stops) - 1)) & (ys <= (i + 1) / (len(stops) - 1))
        t = (ys[seg] - i / (len(stops) - 1)) * (len(stops) - 1)
        for ch in range(3):
            grad[seg, :, ch] = stops[i][ch] + \
                (stops[i + 1][ch] - stops[i][ch]) * t[:, None]
    glow_layer = Image.new("RGBA", (W, H), (255, 80, 205, 0))
    glow_layer.putalpha(mask.point(lambda a: int(a * 0.9)))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(20))
    img.paste(glow_layer, (0, 0), glow_layer)
    outline = mask.filter(ImageFilter.MaxFilter(7))
    dark = Image.new("RGBA", (W, H), (12, 7, 38, 0))
    dark.putalpha(outline)
    img.paste(dark, (0, 0), dark)
    img.paste(Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), "RGB"),
              (0, 0), mask)
    if sub:
        sfont = ImageFont.truetype(FONT_SANS, sub_size)
        sw = [sfont.getlength(ch) for ch in sub]
        stotal = sum(sw) + 11 * (len(sub) - 1)
        sy = cy + size * .82
        d = ImageDraw.Draw(img, "RGBA")
        # rules start at the same safe margin as the title above
        inset = int(safe_source)
        for x0, x1 in [(inset, (W - stotal) / 2 - 34),
                       ((W + stotal) / 2 + 34, W - inset)]:
            if x1 > x0 + 24:
                d.line([x0, sy, x1, sy], fill=(255, 205, 140, 225), width=4)
                d.ellipse([x0 - 5, sy - 5, x0 + 5, sy + 5],
                          fill=(255, 225, 170, 255))
                d.ellipse([x1 - 5, sy - 5, x1 + 5, sy + 5],
                          fill=(255, 225, 170, 255))
        x = (W - stotal) / 2
        for ch, wd in zip(sub, sw):
            d.text((x + 2, sy + 2), ch, font=sfont,
                   fill=(8, 4, 30, 230), anchor="lm")
            d.text((x, sy), ch, font=sfont,
                   fill=(222, 246, 255, 255), anchor="lm")
            x += wd + 11
    return img


# ---------------------------------------------------------------- scenes
def finish(img):
    return grade(bloom(img))


def scene1():
    """Opening hero shot: the traveller before a chrome portal ring,
    galaxy light spilling out, big chrome title."""
    img = vgrad([(0, (16, 10, 62)), (0.42, (64, 22, 118)),
                 (0.75, (38, 20, 92)), (1, (14, 14, 56))])
    img = nebula(img, 11, [(96, 36, 168), (196, 62, 196), (52, 168, 224)],
                 strength=0.85, horizon=0.92)
    img = nebula(img, 12, [(30, 90, 190), (80, 60, 210), (240, 120, 210)],
                 strength=0.45, horizon=0.8)
    img = stars(img, 13, 620, ymax=1560, milky_way=True)
    img = radial_glow(img, W // 2, 900, 620, (255, 140, 230), 0.34)
    img = light_rays(img, W // 2, 900, 640, (255, 205, 240), alpha=26,
                     n=14, spin=0.2)
    img = sigil(img, W // 2, 900, 392, colour=(120, 240, 255), alpha=165)
    img = chrome_ring(img, W // 2, 900, 448, 448, width=34)
    img = glow_dot(img, W // 2, 900, 96, (255, 190, 245), strength=0.9)
    # small floating islets flanking the portal
    img = floating_island(img, 150, 1180, 210, seed=15)
    img = floating_island(img, 936, 1080, 240, seed=16,
                          crystal_hue=(255, 170, 235))
    img = ridge(img, 1590, 44, (44, 30, 96), (16, 12, 52), seed=17)
    img = mist(img, 1580, colour=(210, 190, 255), alpha=42)
    img = ridge(img, 1700, 52, (28, 20, 74), (10, 9, 40), seed=18,
                rim=(255, 150, 230))
    for cx, hgt, wd, hue in [(96, 330, 92, (120, 235, 255)),
                             (986, 390, 108, (255, 150, 230))]:
        img = crystal(img, cx, 1880, hgt, wd, hue=hue, seed=cx)
    img = traveller(img, W // 2, 1852, 918)
    img = finish(img)
    img = chrome_text(img, "ASTRAL AGE", 252, 128,
                      sub="ONE MINUTE OF STAR MAGIC", sub_size=40)
    return img


def scene2():
    """The traveller, from behind on a cliff, gazes at a ringed planet
    over a misty crystal sea."""
    img = vgrad([(0, (8, 26, 76)), (0.45, (18, 78, 132)),
                 (0.78, (16, 58, 108)), (1, (10, 34, 78))])
    img = nebula(img, 21, [(24, 110, 190), (52, 170, 215), (150, 110, 230)],
                 strength=0.72, horizon=0.86)
    img = stars(img, 22, 680, ymax=1420, milky_way=True)
    img = planet(img, 596, 606, 268,
                 [(36, 104, 172), (96, 196, 220), (205, 248, 244)],
                 ring=True, seed=23)
    img = planet(img, 168, 268, 62,
                 [(120, 130, 200), (190, 200, 240), (245, 248, 255)],
                 ring=False, seed=24)
    img = glow_dot(img, 908, 252, 42, (255, 226, 175), strength=0.95)
    # shooting star
    img = ribbon(img, [(120, 470), (300, 400), (470, 338)],
                 (190, 240, 255), width=9, alpha=130)
    img = sparkle(img, 478, 334, 30, alpha=235)
    # distant crystal spires across the mist sea
    for cx, hgt, wd in [(120, 300, 78), (238, 210, 58), (872, 340, 92),
                        (982, 240, 66)]:
        img = crystal(img, cx, 1520, hgt, wd, hue=(96, 224, 248), seed=cx)
    img = ridge(img, 1460, 40, (30, 78, 128), (14, 44, 88), seed=25)
    img = mist(img, 1500, alpha=58, height=110)
    img = mist(img, 1620, colour=(200, 240, 255), alpha=44, height=90)
    # foreground cliff sweeping in from the lower left
    cliff = [(-60, 1920), (-60, 1560), (210, 1470), (470, 1520),
             (640, 1640), (700, 1920)]
    img = gradient_polygon(img, chaikin(cliff, 2), (62, 90, 158),
                           (28, 46, 102))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(
        chaikin(cliff[:5], 2, closed=False), fill=(170, 235, 255, 210),
        width=5)
    img.paste(layer, (0, 0), layer)
    img = crystal(img, 128, 1600, 250, 72, hue=(130, 240, 255), seed=27)
    img = crystal(img, 952, 1860, 360, 104, hue=(150, 200, 255), seed=28)
    img = crystal(img, 812, 1896, 250, 76, hue=(120, 235, 250), seed=29)
    img = mist(img, 1780, colour=(205, 242, 255), alpha=40, height=80)
    rng = random.Random(30)  # sparkle reflections on the mist sea
    for _ in range(36):
        img = glow_dot(img, rng.uniform(560, 1040), rng.uniform(1560, 1860),
                       rng.uniform(5, 11), (180, 240, 255), strength=0.45)
    img = traveller(img, 392, 1612, 590, back=True)
    return finish(img)


def scene3():
    """Retro striped sun, a chrome triangle gate, violet dunes; the
    traveller walks toward the light."""
    img = vgrad([(0, (38, 10, 84)), (0.4, (128, 32, 128)),
                 (0.72, (92, 26, 104)), (1, (44, 16, 78))])
    img = nebula(img, 31, [(150, 40, 150), (220, 70, 170), (110, 60, 210)],
                 strength=0.55, horizon=0.72)
    img = stars(img, 32, 420, ymax=880)
    cx, cy, r = W // 2, 800, 382
    img = radial_glow(img, cx, cy, 640, (255, 120, 190), 0.40)
    sun = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sun)
    for i in range(72):
        y0 = cy - r + i * (2 * r / 72)
        col = lerp((255, 234, 150), (255, 72, 172), i / 71)
        sd.rectangle([cx - r, y0, cx + r, y0 + 2 * r / 72 + 1],
                     fill=col + (255,))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    md = ImageDraw.Draw(mask)
    y, gap = cy + 36, 6
    while y < cy + r:
        md.rectangle([cx - r, y, cx + r, y + gap], fill=0)
        y += 48
        gap += 6
    img.paste(sun, (0, 0), mask)
    # chrome triangle gate standing in front of the sun
    tri = [(cx, 452), (cx - 352, 1308), (cx + 352, 1308)]
    img = screen_draw(img, lambda d: d.line(
        tri + [tri[0]], fill=(110, 235, 255, 120), width=52,
        joint="curve"), blur=26)
    d = ImageDraw.Draw(img, "RGBA")
    d.line(tri + [tri[0]], fill=(238, 250, 255, 255), width=19,
           joint="curve")
    d.line(tri + [tri[0]], fill=(130, 190, 240, 255), width=7,
           joint="curve")
    for x, y in tri:
        img = glow_dot(img, x, y, 30, (190, 245, 255), strength=0.9)
    img = sigil(img, cx, 1010, 168, colour=(255, 225, 170), alpha=190,
                spin=0.4)
    # distant sky-mantas
    for mx, my, s in [(196, 330, 46), (884, 262, 58), (790, 392, 34)]:
        pts = [(mx - s, my), (mx - s * .3, my - s * .34), (mx, my - s * .1),
               (mx + s * .3, my - s * .34), (mx + s, my),
               (mx + s * .25, my + s * .22), (mx, my + s * .42),
               (mx - s * .25, my + s * .22)]
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(chaikin(pts, 2), fill=(86, 50, 142, 220))
        img.paste(layer, (0, 0), layer)
    # layered dunes with lit crests
    for base, top, bot, seed, rim in [
            (1340, (116, 44, 128), (62, 24, 92), 33, (255, 170, 210)),
            (1500, (84, 32, 104), (42, 18, 72), 34, (255, 140, 205)),
            (1660, (52, 24, 84), (24, 12, 54), 35, (190, 160, 255))]:
        rng = random.Random(seed)
        crest = [(x, base + 58 * math.sin(x / 270 + seed) +
                  rng.uniform(-7, 7)) for x in range(-60, W + 61, 60)]
        img = gradient_polygon(
            img, crest + [(W + 60, H + 60), (-60, H + 60)], top, bot)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).line(crest, fill=rim + (170,), width=4)
        img.paste(layer, (0, 0), layer)
    img = crystal(img, 118, 1760, 300, 84, hue=(255, 150, 215), seed=36)
    img = crystal(img, 968, 1820, 360, 100, hue=(255, 180, 190), seed=37)
    img = traveller(img, 398, 1786, 560, flip=True)
    return finish(img)


def scene4():
    """Crystal forest: giant glowing shards, a small ringed moon, the
    traveller on a path of light."""
    img = vgrad([(0, (10, 44, 74)), (0.45, (18, 104, 116)),
                 (0.78, (14, 72, 96)), (1, (10, 44, 74))])
    img = nebula(img, 41, [(22, 130, 150), (40, 200, 190), (110, 130, 240)],
                 strength=0.66, horizon=0.85)
    img = stars(img, 42, 560, ymax=1180, milky_way=True)
    img = planet(img, 292, 330, 122,
                 [(52, 140, 180), (110, 215, 215), (215, 252, 246)],
                 ring=True, seed=43, ring_tilt=0.26)
    img = glow_dot(img, 856, 300, 48, (190, 255, 230), strength=0.9)
    back = [(104, 880, 176, (80, 215, 240)), (318, 620, 124, (130, 180, 255)),
            (764, 700, 150, (90, 240, 215)), (968, 940, 196, (110, 200, 255)),
            (560, 520, 104, (150, 160, 255))]
    for cx, hgt, wd, hue in back:
        img = crystal(img, cx, 1560, hgt, wd, hue=hue,
                      lean=random.Random(cx).uniform(-36, 36), seed=cx)
    img = ridge(img, 1500, 38, (20, 74, 96), (10, 42, 66), seed=44,
                rim=(150, 255, 230))
    img = mist(img, 1460, colour=(160, 255, 235), alpha=46)
    # path of light leading to the traveller
    path = [(430, 1920), (505, 1620), (575, 1620), (660, 1920)]
    img = screen_draw(img, lambda d: d.polygon(
        path, fill=(150, 255, 230, 52)), blur=22)
    img = traveller(img, 540, 1796, 730)
    for cx, hgt, wd in [(118, 430, 116), (962, 500, 134), (838, 290, 82)]:
        img = crystal(img, cx, 1890, hgt, wd, hue=(140, 250, 230), seed=cx)
    rng = random.Random(45)
    for _ in range(52):  # fireflies
        img = glow_dot(img, rng.uniform(50, W - 50),
                       rng.uniform(520, 1680), rng.uniform(7, 16),
                       (175, 255, 225), strength=0.55)
    return finish(img)


def scene5():
    """The spell: a vast double sigil ignites; the traveller, seen from
    behind, raises the crescent staff into swirling energy ribbons."""
    img = vgrad([(0, (34, 8, 78)), (0.45, (96, 20, 128)),
                 (0.78, (56, 16, 98)), (1, (26, 10, 66))])
    img = nebula(img, 51, [(120, 36, 180), (215, 66, 215), (80, 90, 235)],
                 strength=0.8, horizon=0.9)
    img = stars(img, 52, 620, ymax=1520)
    img = radial_glow(img, W // 2, 830, 660, (255, 130, 235), 0.36)
    img = light_rays(img, W // 2, 830, 700, (255, 180, 245), alpha=24,
                     n=16, spin=0.12)
    img = sigil(img, W // 2, 830, 472, colour=(255, 150, 240), alpha=232,
                spin=0.12)
    img = sigil(img, W // 2, 830, 318, colour=(135, 242, 255), alpha=205,
                spin=-0.22)
    img = glow_dot(img, W // 2, 830, 124, (255, 215, 252), strength=1.0)
    # energy ribbons spiralling around the sigil
    for phase, colour in [(0.0, (255, 130, 230)), (2.1, (120, 235, 255)),
                          (4.2, (255, 205, 140))]:
        pts = []
        for i in range(25):
            t = i / 24
            a = phase + t * math.tau * 1.15
            r = 210 + 330 * t
            pts.append((W // 2 + r * math.cos(a), 830 + r * math.sin(a) * .96))
        img = ribbon(img, pts, colour, width=19, alpha=128)
    # floating shards caught in the spell
    rng = random.Random(53)
    for _ in range(15):
        x, y = rng.uniform(80, W - 80), rng.uniform(300, 1420)
        if abs(x - W // 2) < 190 and y > 1080:
            continue
        s = rng.uniform(20, 56)
        img = crystal_shard(img, x, y + s, s * 1.9, s * .8,
                            (215, 160, 255), lean=rng.uniform(-14, 14))
        img = glow_dot(img, x, y, 12, (255, 190, 250), strength=0.5)
    img = ridge(img, 1630, 46, (40, 24, 88), (16, 10, 50), seed=54,
                rim=(255, 160, 240))
    img = mist(img, 1590, colour=(255, 185, 248), alpha=40)
    img = traveller(img, W // 2, 1826, 800, back=True)
    return finish(img)


def scene6():
    """A chrome-bellied star-whale swims the nebula; the traveller
    watches from a floating island."""
    img = vgrad([(0, (12, 16, 78)), (0.45, (36, 44, 140)),
                 (0.78, (26, 36, 112)), (1, (14, 22, 80))])
    img = nebula(img, 61, [(52, 80, 205), (120, 110, 235), (225, 100, 220)],
                 strength=0.88)
    img = nebula(img, 62, [(30, 120, 200), (70, 190, 225), (255, 160, 225)],
                 strength=0.4, horizon=0.75)
    img = stars(img, 63, 760, ymax=1700, milky_way=True)
    img = planet(img, 884, 262, 96,
                 [(96, 110, 190), (150, 170, 230), (222, 234, 255)],
                 ring=False, seed=64)
    img = glow_dot(img, 168, 300, 40, (255, 226, 175), strength=0.9)
    img = star_whale(img, cx=540, cy=682, scale=0.97)
    # drifting motes of light between whale and island
    rng = random.Random(65)
    for _ in range(30):
        img = glow_dot(img, rng.uniform(90, 990), rng.uniform(1040, 1360),
                       rng.uniform(5, 12), (175, 240, 255), strength=0.5)
    img = floating_island(img, 540, 1520, 452, seed=66)
    img = floating_island(img, 142, 1280, 184, seed=67,
                          crystal_hue=(255, 170, 235))
    img = floating_island(img, 946, 1360, 196, seed=68)
    img = traveller(img, 482, 1528, 462, back=True)
    return finish(img)


def scene7():
    """Chrome temple arches under an eclipse; the traveller ascends
    the steps toward a doorway of light."""
    img = vgrad([(0, (24, 14, 72)), (0.45, (84, 40, 128)),
                 (0.78, (52, 30, 98)), (1, (28, 18, 70))])
    img = nebula(img, 71, [(110, 60, 190), (175, 95, 220), (70, 150, 220)],
                 strength=0.62, horizon=0.8)
    img = stars(img, 72, 600, ymax=1240)
    # eclipse with a rayed corona
    img = light_rays(img, W // 2, 452, 470, (255, 220, 170), alpha=30,
                     n=18, spin=0.1)
    img = glow_dot(img, W // 2, 452, 205, (255, 216, 160), strength=1.0)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([W // 2 - 168, 284, W // 2 + 168, 620], fill=(14, 10, 44, 255))
    d.ellipse([W // 2 - 168, 284, W // 2 + 168, 620],
              outline=(255, 236, 198, 255), width=8)
    # a small sigil etched on the dark disc
    img = sigil(img, W // 2, 452, 104, colour=(255, 214, 160), alpha=105,
                spin=0.3)
    # receding chrome arches
    for i, (half, top, base, wd) in enumerate([
            (472, 580, 1640, 36), (384, 700, 1640, 29),
            (300, 820, 1640, 23), (220, 932, 1640, 18)]):
        col = lerp((232, 244, 255), (128, 150, 218), i / 3)
        img = screen_draw(img, lambda dd, half=half, top=top, wd=wd:
                          dd.arc([W // 2 - half, top, W // 2 + half,
                                  top + 2 * half], start=180, end=360,
                                 fill=(130, 215, 255, 85), width=wd + 24),
                          blur=18)
        d = ImageDraw.Draw(img, "RGBA")
        d.arc([W // 2 - half, top, W // 2 + half, top + 2 * half],
              start=180, end=360, fill=col + (255,), width=wd)
        d.line([W // 2 - half, top + half, W // 2 - half, base],
               fill=col + (255,), width=wd)
        d.line([W // 2 + half, top + half, W // 2 + half, base],
               fill=col + (255,), width=wd)
        # gold capital where arch meets pillar
        for sx in (W // 2 - half, W // 2 + half):
            d.ellipse([sx - wd * .8, top + half - wd * .8,
                       sx + wd * .8, top + half + wd * .8],
                      fill=(255, 208, 130, 255))
    # floating lanterns flanking the aisle
    for lx, ly in [(150, 1080), (930, 1080), (196, 1330), (884, 1330)]:
        img = glow_dot(img, lx, ly, 44, (255, 205, 140), strength=0.9)
        d = ImageDraw.Draw(img, "RGBA")
        d.polygon([(lx, ly - 34), (lx + 24, ly), (lx, ly + 34),
                   (lx - 24, ly)], outline=(255, 226, 175, 255), width=4)
    # doorway of light at the vanishing point
    img = radial_glow(img, W // 2, 1280, 360, (255, 228, 175), 0.5)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([W // 2 - 92, 1010, W // 2 + 92, 1520], radius=92,
                        fill=(255, 243, 212, 255))
    d.rounded_rectangle([W // 2 - 92, 1010, W // 2 + 92, 1520], radius=92,
                        outline=(255, 255, 255, 255), width=6)
    # an inner gold arch and a brighter core give the flat doorway
    # depth against the pale chrome arches around it
    d.rounded_rectangle([W // 2 - 66, 1036, W // 2 + 66, 1520], radius=66,
                        outline=(232, 176, 92, 235), width=5)
    d.rounded_rectangle([W // 2 - 40, 1062, W // 2 + 40, 1520], radius=40,
                        fill=(255, 252, 238, 255))
    # steps with lit edges
    for i in range(6):
        y = 1520 + i * 60
        half = 160 + i * 66
        img = gradient_polygon(
            img, [(W // 2 - half, y), (W // 2 + half, y),
                  (W // 2 + half, y + 34), (W // 2 - half, y + 34)],
            (52, 42, 104), (30, 24, 74))
        d = ImageDraw.Draw(img, "RGBA")
        d.line([W // 2 - half, y, W // 2 + half, y],
               fill=(205, 232, 255, 215), width=4)
    img = crystal(img, 104, 1880, 330, 94, hue=(255, 205, 150), seed=73)
    img = crystal(img, 976, 1880, 330, 94, hue=(255, 205, 150), seed=74)
    img = traveller(img, W // 2, 1816, 540, back=True)
    return finish(img)


def scene8():
    """Finale: the portal opens on a galaxy; the traveller returns to
    face us, title over the light. The journey begins."""
    img = vgrad([(0, (12, 20, 76)), (0.42, (48, 38, 128)),
                 (0.75, (30, 34, 102)), (1, (14, 24, 72))])
    img = nebula(img, 81, [(40, 130, 205), (70, 200, 230), (240, 120, 215)],
                 strength=0.85, horizon=0.92)
    img = stars(img, 82, 700, ymax=1580, milky_way=True)
    img = radial_glow(img, W // 2, 880, 640, (170, 220, 255), 0.36)
    # galaxy swirl inside the ring
    rng = random.Random(83)

    def swirl(d):
        for arm in range(3):
            for i in range(320):
                t = i / 320
                a = arm * math.tau / 3 + t * 3.7
                r = 24 + t * 372
                x = W // 2 + r * math.cos(a)
                y = 880 + r * math.sin(a)
                s = 3 + 11 * (1 - t)
                col = lerp((255, 238, 200), (110, 190, 255), t)
                if arm == 1:
                    col = lerp((255, 214, 240), (248, 130, 220), t)
                d.ellipse([x - s, y - s, x + s, y + s],
                          fill=col + (int(145 * (1 - t * .5)),))
        for _ in range(240):  # halo stars around the galaxy
            a, rr = rng.uniform(0, math.tau), 120 + 330 * math.sqrt(
                rng.random())
            x, y = W // 2 + rr * math.cos(a), 880 + rr * math.sin(a)
            d.ellipse([x - 2.4, y - 2.4, x + 2.4, y + 2.4],
                      fill=(220, 240, 255, 170))

    img = screen_draw(img, swirl, blur=13)
    img = screen_draw(img, swirl, blur=2)
    img = glow_dot(img, W // 2, 880, 118, (255, 240, 205), strength=1.0)
    img = sigil(img, W // 2, 880, 428, colour=(255, 200, 245), alpha=155,
                spin=0.3)
    img = chrome_ring(img, W // 2, 880, 468, 468, width=34,
                      glow=(255, 175, 235))
    img = floating_island(img, 146, 1220, 200, seed=85,
                          crystal_hue=(255, 175, 238))
    img = floating_island(img, 940, 1140, 226, seed=86)
    img = ridge(img, 1600, 46, (36, 36, 100), (15, 18, 58), seed=87)
    img = mist(img, 1560, colour=(195, 235, 255), alpha=42)
    img = ridge(img, 1710, 50, (24, 26, 80), (10, 13, 46), seed=88,
                rim=(150, 230, 255))
    for cx, hgt, wd, hue in [(92, 350, 98, (255, 165, 235)),
                             (990, 410, 112, (125, 240, 255))]:
        img = crystal(img, cx, 1886, hgt, wd, hue=hue, seed=cx)
    img = traveller(img, W // 2, 1852, 880)
    img = finish(img)
    img = chrome_text(img, "ASTRAL AGE", 244, 128,
                      sub="THE JOURNEY BEGINS", sub_size=44)
    return img


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8]


# ---------------------------------------------------------------- audio
def synth_audio(path, seconds=40.5, rate=44100):
    """Original synth-pad score: slow chords, plucked arpeggio, soft
    bass and a bell chime at each scene change."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    left = np.zeros(n)
    right = np.zeros(n)

    def freq(midi):
        return 440.0 * 2 ** ((midi - 69) / 12)

    def add(signal, start, gain=1.0, pan=0.0):
        i0 = int(start * rate)
        i1 = min(n, i0 + len(signal))
        if i1 <= i0:
            return
        seg = signal[:i1 - i0] * gain
        left[i0:i1] += seg * math.sqrt((1 - pan) / 2) * math.sqrt(2)
        right[i0:i1] += seg * math.sqrt((1 + pan) / 2) * math.sqrt(2)

    chords = [  # Dm - Bb - F - C, the traveller's road
        [50, 53, 57, 62], [46, 50, 53, 58],
        [53, 57, 60, 65], [48, 52, 55, 60],
    ]
    chord_len = seconds / 4
    for ci, chord in enumerate(chords):
        start = ci * chord_len
        dur = chord_len + 2.4
        tt = np.arange(int(dur * rate)) / rate
        env = np.clip(tt / 2.2, 0, 1) * np.clip((dur - tt) / 2.4, 0, 1)
        env = env ** 1.4
        for ni, midi in enumerate(chord):
            for detune, pan in [(-4, -0.55), (0, 0.0), (4, 0.55)]:
                f = freq(midi) * 2 ** (detune / 1200)
                wave_ = (np.sin(2 * np.pi * f * tt) +
                         0.38 * np.sin(4 * np.pi * f * tt) +
                         0.14 * np.sin(6 * np.pi * f * tt))
                trem = 0.86 + 0.14 * np.sin(2 * np.pi * 0.11 * tt + ni)
                add(wave_ * env * trem, start, gain=0.052, pan=pan)
        f = freq(chord[0] - 12)  # root bass
        bass = np.sin(2 * np.pi * f * tt) + \
            0.3 * np.sin(4 * np.pi * f * tt)
        add(bass * env, start, gain=0.16, pan=0.0)

    # plucked arpeggio, D minor pentatonic, with a dotted echo
    scale = [62, 65, 69, 72, 74, 77, 74, 72, 69, 65]
    step = 0.5075
    k = 0
    start = 1.2
    while start < seconds - 2.0:
        midi = scale[k % len(scale)] + (12 if (k // len(scale)) % 2 else 0)
        dur = 1.6
        tt = np.arange(int(dur * rate)) / rate
        f = freq(midi)
        pluck = (np.sin(2 * np.pi * f * tt) +
                 0.45 * np.sin(4 * np.pi * f * tt) +
                 0.18 * np.sin(6 * np.pi * f * tt)) * np.exp(-tt * 3.4)
        pan = 0.6 * math.sin(k * 1.7)
        gain = 0.11 * min(1.0, start / 4) * \
            min(1.0, (seconds - start) / 5)
        add(pluck, start, gain=gain, pan=pan)
        add(pluck, start + step * 1.5, gain=gain * 0.38, pan=-pan)
        start += step
        k += 1

    # bell chimes marking the eight scenes
    for i, midi in enumerate([74, 77, 81, 79, 84, 81, 86, 89]):
        dur = 2.6
        tt = np.arange(int(dur * rate)) / rate
        f = freq(midi)
        bell = (np.sin(2 * np.pi * f * tt) +
                0.5 * np.sin(2 * np.pi * f * 2.76 * tt) +
                0.22 * np.sin(2 * np.pi * f * 5.4 * tt)) * np.exp(-tt * 1.9)
        add(bell, 0.35 + i * 5.0, gain=0.075, pan=0.35 * math.sin(i * 2.1))

    # high shimmer
    shimmer = np.sin(2 * np.pi * freq(86) * t) * \
        (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t)) ** 2
    add(shimmer, 0, gain=0.012, pan=0.3)

    fade = np.clip(t / 1.6, 0, 1) * np.clip((seconds - t) / 2.6, 0, 1)
    stereo = np.stack([left * fade, right * fade], axis=1)
    peak = np.max(np.abs(stereo)) or 1.0
    stereo = np.clip(stereo / peak * 0.82, -1, 1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- assembly
def build():
    os.makedirs(BUILD, exist_ok=True)
    scene_files = []
    for i, fn in enumerate(SCENES):
        path = os.path.join(BUILD, f"scene-{i}.png")
        fn().save(path)
        scene_files.append(path)
        print(f"scene {i + 1}/8 drawn", flush=True)
    audio = os.path.join(BUILD, "score.wav")
    synth_audio(audio)
    print("score synthesised", flush=True)

    seg, fade = 5.5, 0.5           # 8 scenes, crossfades every 5 s
    # gentle drifts on a 1.1x upscale; subjects stay clear of the edges
    pans = [  # (x expr, y expr) over the 1188x2112 frame
        ("54", "150-84*t/5.5"), ("18+72*t/5.5", "96"),
        ("90-72*t/5.5", "120"), ("30+48*t/5.5", "108"),
        ("54", "168-120*t/5.5"), ("18+72*t/5.5", "108"),
        ("54", "54+96*t/5.5"), ("54", "84+64*t/5.5"),
    ]
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
    for path in scene_files:
        cmd += ["-loop", "1", "-framerate", "30", "-t", str(seg),
                "-i", path]
    cmd += ["-i", audio]
    filters = []
    for i, (x, y) in enumerate(pans):
        filters.append(
            f"[{i}:v]scale=1188:2112,crop=1080:1920:x='{x}':y='{y}',"
            f"eq=saturation=1.05,vignette=PI/6,setsar=1,fps=30[v{i}]")
    prev = "v0"
    for i in range(1, 8):
        out = f"x{i}"
        filters.append(
            f"[{prev}][v{i}]xfade=transition=fade:duration={fade}:"
            f"offset={5 * i}[{out}]")
        prev = out
    filters.append(f"[{prev}]format=yuv420p[vout]")
    out_path = os.path.join(HERE, "video.mp4")
    cmd += ["-filter_complex", ";".join(filters),
            "-map", "[vout]", "-map", "8:a",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-c:a", "aac", "-b:a", "160k", "-shortest",
            "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True)
    print(out_path)
    return out_path


if __name__ == "__main__":
    build()
