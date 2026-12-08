#!/usr/bin/env python3
"""Astral Age: One Minute of Star Magic.

Builds a 40-second vertical MP4 pilot for an 80s New Age space-magic
fantasy series, entirely from original procedural artwork and original
synthesised sound. No borrowed assets of any kind.

Eight equal scenes are drawn with Pillow/NumPy, panned slowly and
crossfaded with ffmpeg, and scored with a synth-pad soundtrack written
sample by sample in Python.

Usage:  python3 make_video.py
Output: video.mp4 next to this file (1080x1920, H.264 + AAC).
"""
import math
import os
import random
import struct
import subprocess
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS_LIGHT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- colours
def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def vgrad(top, mid, bot, w=W, h=H):
    """Vertical three-stop gradient as an RGB image."""
    t = np.linspace(0, 1, h)[:, None, None]
    top = np.array(top, float)[None, None, :]
    mid = np.array(mid, float)[None, None, :]
    bot = np.array(bot, float)[None, None, :]
    upper = top + (mid - top) * (t / 0.55)
    lower = mid + (bot - mid) * ((t - 0.55) / 0.45)
    arr = np.where(t < 0.55, upper, lower)
    arr = np.repeat(arr, w, axis=1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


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
    total = (total - total.min()) / max(1e-6, total.max() - total.min())
    return total


def nebula(img, seed, cloud_colours, strength=0.85, horizon=1.0):
    """Layer glowing nebula clouds over a gradient sky."""
    rng = np.random.default_rng(seed)
    base = np.array(img, float)
    clouds = fbm(rng, W, H)
    clouds = np.clip((clouds - 0.38) / 0.62, 0, 1) ** 1.6
    fade = np.linspace(1, 0, H)[:, None] ** 0.4
    if horizon < 1.0:
        fade = fade * np.clip((horizon * H - np.arange(H)) / (0.25 * H),
                               0, 1)[:, None]
    tint = fbm(rng, W, H, octaves=(3, 6, 12))
    c0 = np.array(cloud_colours[0], float)
    c1 = np.array(cloud_colours[1], float)
    colour = c0[None, None, :] * (1 - tint[:, :, None]) + \
        c1[None, None, :] * tint[:, :, None]
    alpha = (clouds * fade * strength)[:, :, None]
    out = base * (1 - alpha) + colour * alpha
    # bright cores where the cloud is densest
    core = np.clip((clouds - 0.72) / 0.28, 0, 1) ** 2 * fade
    out += core[:, :, None] * np.array([70, 55, 80], float)[None, None, :]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def stars(img, seed, n=420, ymax=H, bright=255):
    rng = random.Random(seed)
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, ymax)
        r = rng.choice([1, 1, 1, 1.6, 2.2, 3.0])
        b = int(rng.uniform(0.35, 1.0) * bright)
        tint = rng.choice([(b, b, b), (b, int(b * .85), int(b * .6)),
                           (int(b * .7), int(b * .9), b)])
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint)
        if r > 2.4:  # sparkle cross on the brightest
            d.line([x - 9, y, x + 9, y], fill=tint, width=1)
            d.line([x, y - 9, x, y + 9], fill=tint, width=1)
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
        for i in range(10, 0, -1):
            rr = r * i / 3.2
            a = int(26 * strength * (11 - i) / 10)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                      fill=colour + (a,))
        d.ellipse([cx - r * .32, cy - r * .32, cx + r * .32, cy + r * .32],
                  fill=(255, 255, 255, 235))
    return screen_draw(img, draw, blur=6)


# ---------------------------------------------------------------- shapes
def chrome_ring(img, cx, cy, rx, ry, width=26, glow=(90, 220, 255)):
    """Metallic elliptical ring: vertical chrome gradient inside a mask."""
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    md.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=255,
               width=width)
    stops = [(30, 40, 70), (235, 245, 255), (90, 120, 170),
             (250, 225, 190), (40, 55, 95), (200, 225, 255)]
    grad = np.zeros((H, W, 3), float)
    ys = np.linspace(0, 1, H)
    for i in range(len(stops) - 1):
        seg = (ys >= i / (len(stops) - 1)) & (ys <= (i + 1) / (len(stops) - 1))
        t = (ys[seg] - i / (len(stops) - 1)) * (len(stops) - 1)
        for ch in range(3):
            grad[seg, :, ch] = stops[i][ch] + \
                (stops[i + 1][ch] - stops[i][ch]) * t[:, None]
    ring = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), "RGB")
    img = screen_draw(img, lambda d: d.ellipse(
        [cx - rx, cy - ry, cx + rx, cy + ry], outline=glow + (90,),
        width=width + 34), blur=26)
    img.paste(ring, (0, 0), mask)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
              outline=(255, 255, 255, 120), width=3)
    return img


def sigil(img, cx, cy, r, colour=(120, 240, 255), alpha=210, spin=0.0):
    """Glowing circular spell sigil: rings, ticks, triangles, runes."""
    def draw(d):
        for rr, wd in [(r, 5), (r * .86, 3), (r * .62, 4), (r * .30, 3)]:
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                      outline=colour + (alpha,), width=wd)
        for k in range(36):  # tick ring
            a = spin + k * math.tau / 36
            r1, r2 = r * .86, r * (0.97 if k % 3 == 0 else 0.92)
            d.line([cx + r1 * math.cos(a), cy + r1 * math.sin(a),
                    cx + r2 * math.cos(a), cy + r2 * math.sin(a)],
                   fill=colour + (alpha,), width=3)
        for k in range(12):  # rune marks between the outer rings
            a = spin + k * math.tau / 12 + 0.13
            x, y = cx + r * .74 * math.cos(a), cy + r * .74 * math.sin(a)
            s = r * .045
            d.line([x - s, y + s, x, y - s, x + s, y + s],
                   fill=colour + (alpha,), width=3)
            d.line([x - s, y, x + s, y], fill=colour + (alpha,), width=2)
        for flip in (1, -1):  # two opposed triangles
            pts = []
            for k in range(3):
                a = spin - math.pi / 2 * flip + k * math.tau / 3
                pts.append((cx + r * .62 * math.cos(a),
                            cy + r * .62 * math.sin(a)))
            d.line(pts + [pts[0]], fill=colour + (alpha,), width=4)
        for k in range(6):  # nodes on the inner ring
            a = spin + k * math.tau / 6
            x, y = cx + r * .30 * math.cos(a), cy + r * .30 * math.sin(a)
            d.ellipse([x - 7, y - 7, x + 7, y + 7],
                      fill=(255, 255, 255, alpha))
    img = screen_draw(img, draw, blur=10)
    img = screen_draw(img, draw, blur=0)
    return img


def crystal(img, cx, base_y, height, width, hue=(110, 230, 255), lean=0.0):
    """Faceted crystal shard with lit and shaded faces."""
    tip = (cx + lean, base_y - height)
    left = (cx - width / 2, base_y)
    right = (cx + width / 2, base_y)
    mid_l = (cx - width * .30, base_y - height * .62)
    mid_r = (cx + width * .30, base_y - height * .62)
    centre = (cx + lean * .4, base_y - height * .45)
    dark = tuple(int(c * .28) for c in hue)
    mid = tuple(int(c * .55) for c in hue)
    lite = tuple(min(255, int(c * 1.05) + 40) for c in hue)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon([left, mid_l, centre], fill=dark + (235,))
    d.polygon([mid_l, tip, centre], fill=mid + (235,))
    d.polygon([tip, mid_r, centre], fill=lite + (235,))
    d.polygon([mid_r, right, centre], fill=mid + (235,))
    d.polygon([left, centre, right], fill=dark + (235,))
    for a, b in [(left, mid_l), (mid_l, tip), (tip, mid_r), (mid_r, right),
                 (tip, centre), (mid_l, centre), (mid_r, centre)]:
        d.line([a, b], fill=(255, 255, 255, 170), width=3)
    img = screen_draw(img, lambda dd: dd.polygon(
        [left, mid_l, tip, mid_r, right], fill=hue + (70,)), blur=30)
    img.paste(layer, (0, 0), layer)
    return img


def planet(img, cx, cy, r, palette, ring=True, seed=7):
    """Banded planet with terminator shading and an optional ring."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    bands = 0.5 + 0.5 * np.sin((yy - cy) / r * 7.0 +
                               fbm(rng, W, H, (6, 12)) * 2.2)
    c0 = np.array(palette[0], float)
    c1 = np.array(palette[1], float)
    colour = c0[None, None, :] * (1 - bands[:, :, None]) + \
        c1[None, None, :] * bands[:, :, None]
    light = np.clip(1.15 - ((xx - cx) * .55 + (yy - cy) * .35) / r, .12, 1.2)
    base = np.array(img, float)
    shaded = colour * light[:, :, None]
    base[inside] = shaded[inside]
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    img = screen_draw(img, lambda d: d.ellipse(
        [cx - r, cy - r, cx + r, cy + r], outline=palette[1] + (80,),
        width=10), blur=18)
    if ring:
        img = chrome_ring(img, cx, cy + r * .08, r * 1.85, r * .42,
                          width=max(8, int(r * .07)),
                          glow=palette[1])
        # redraw the planet's front over the ring's back half
        front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        fd = ImageDraw.Draw(front)
        fd.pieslice([cx - r, cy - r, cx + r, cy + r], start=0, end=180,
                    fill=(0, 0, 0, 0))
        planet_only = Image.fromarray(
            np.clip(np.where(inside[:, :, None], shaded, 0), 0, 255)
            .astype(np.uint8), "RGB")
        mask = Image.fromarray((inside * 255).astype(np.uint8), "L")
        # keep only the lower half of the disc in front of the ring
        lower = Image.new("L", (W, H), 0)
        ImageDraw.Draw(lower).rectangle([0, cy, W, H], fill=255)
        mask = ImageChops.multiply(mask, lower)
        img.paste(planet_only, (0, 0), mask)
    return img


def ridge(img, base_y, amp, colour, seed, jag=26):
    """Jagged silhouette ridge across the frame."""
    rng = random.Random(seed)
    pts = [(-40, H + 40)]
    x = -40
    while x < W + 40:
        pts.append((x, base_y + rng.uniform(-amp, amp)))
        x += rng.uniform(jag * .6, jag * 1.5)
    pts.append((W + 40, H + 40))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(pts, fill=colour + (255,))
    img.paste(layer, (0, 0), layer)
    return img


def mist(img, y, colour=(180, 220, 255), alpha=46, height=90):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse([-W * .3, y - height, W * 1.3, y + height],
                                  fill=colour + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(38))
    img.paste(layer, (0, 0), layer)
    return img


# ---------------------------------------------------------------- traveller
def _traveller_layer(height, back=False, staff=True, flip=False,
                     cloak=(26, 22, 58), trim=(255, 120, 220),
                     crystal_colour=(140, 245, 255)):
    """The hooded traveller, drawn supersampled. Returns RGBA layer."""
    SS = 3
    w = int(height * 0.86)
    img = Image.new("RGBA", (w * SS, height * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = height * SS / 100.0          # unit: figure is 100 units tall
    cx = w * SS / 2
    side = -1 if flip else 1

    def P(x, y):
        return (cx + side * x * u, y * u)

    # cloak silhouette: curved sides from shoulders to a wide hem
    cloak_pts = []
    for i in range(21):
        t = i / 20
        y = 24 + 76 * t
        half = 15 + 17 * (t ** 1.35) + 2.5 * math.sin(t * math.pi)
        cloak_pts.append(P(-half, y))
    for i in range(20, -1, -1):
        t = i / 20
        y = 24 + 76 * t
        half = 15 + 17 * (t ** 1.35) + 2.5 * math.sin(t * math.pi)
        cloak_pts.append(P(half, y))
    # cloak shading: vertical gradient clipped to the silhouette
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(cloak_pts, fill=255)
    grad = np.zeros((img.size[1], img.size[0], 4), np.uint8)
    top = np.array(cloak + (255,), float)
    bot = np.array((6, 5, 22, 255), float)
    tt = np.linspace(0, 1, img.size[1])[:, None, None]
    grad[:] = (top[None, None, :] * (1 - tt) + bot[None, None, :] * tt)
    img.paste(Image.fromarray(grad, "RGBA"), (0, 0), mask)
    d = ImageDraw.Draw(img)
    # fold lines catching the light
    for fx, a in [(-19, 70), (-9, 95), (3, 80), (14, 60), (23, 45)]:
        pts = [P(fx * (0.55 + 0.45 * t / 100), 34 + t * .62)
               for t in range(0, 101, 10)]
        d.line(pts, fill=(150, 170, 255, a), width=max(2, int(0.55 * u)))
    # shoulder mantle
    mantle = [P(-21, 30), P(-13, 20), P(0, 17), P(13, 20), P(21, 30),
              P(15, 40), P(0, 45), P(-15, 40)]
    d.polygon(mantle, fill=tuple(min(255, c + 26) for c in cloak) + (255,))
    d.line(mantle + [mantle[0]], fill=trim + (200,),
           width=max(2, int(0.7 * u)))
    # sash across the chest
    d.polygon([P(-14, 38), P(13, 55), P(13, 63), P(-14, 46)],
              fill=trim + (215,))
    d.polygon([P(-14, 38), P(13, 55), P(13, 58), P(-14, 41)],
              fill=(255, 220, 250, 160))
    # hood
    hood = [P(-15.5, 4), P(15.5, 4), P(17, 24), P(9, 33), P(-9, 33),
            P(-17, 24)]
    # smooth hood via ellipse + shoulders
    d.ellipse([cx - 16 * u, 0.5 * u, cx + 16 * u, 31 * u],
              fill=tuple(min(255, c + 34) for c in cloak) + (255,))
    d.polygon(hood, fill=tuple(min(255, c + 20) for c in cloak) + (255,))
    d.ellipse([cx - 16 * u, 0.5 * u, cx + 16 * u, 31 * u],
              outline=(170, 220, 255, 190), width=max(2, int(0.8 * u)))
    if back:
        # hood folds seen from behind, a small sigil clasp
        for fx in (-8, 0, 8):
            d.arc([cx + (fx - 7) * u, 3 * u, cx + (fx + 7) * u, 30 * u],
                  start=20, end=160, fill=(140, 165, 240, 110),
                  width=max(2, int(0.6 * u)))
        d.ellipse([cx - 3.4 * u, 33 * u, cx + 3.4 * u, 39.8 * u],
                  outline=crystal_colour + (230,),
                  width=max(2, int(0.7 * u)))
        d.ellipse([cx - 1.2 * u, 35.2 * u, cx + 1.2 * u, 37.6 * u],
                  fill=(255, 255, 255, 255))
    else:
        # shadowed face with two glowing eyes
        d.ellipse([cx - 10.5 * u, 6 * u, cx + 10.5 * u, 29 * u],
                  fill=(4, 4, 16, 255))
        d.arc([cx - 10.5 * u, 6 * u, cx + 10.5 * u, 29 * u],
              start=200, end=340, fill=trim + (170,),
              width=max(2, int(0.7 * u)))
        for ex in (-4.6, 4.6):
            x, y = P(ex, 16.5)
            d.ellipse([x - 1.9 * u, y - 1.15 * u, x + 1.9 * u, y + 1.15 * u],
                      fill=crystal_colour + (255,))
            d.ellipse([x - .8 * u, y - .55 * u, x + .8 * u, y + .55 * u],
                      fill=(255, 255, 255, 255))
    if staff:
        sx = cx + side * 27 * u
        d.line([sx, 12 * u, sx + side * 3 * u, 99 * u],
               fill=(52, 40, 78, 255), width=max(3, int(1.7 * u)))
        d.line([sx - side * .7 * u, 12 * u, sx + side * 2.3 * u, 99 * u],
               fill=(190, 210, 255, 170), width=max(1, int(0.55 * u)))
        # sleeve reaching to the staff
        d.polygon([P(12, 34), P(27, 46), P(26, 54), P(13, 46)],
                  fill=tuple(min(255, c + 14) for c in cloak) + (255,))
        # crystal crowning the staff
        ccx, ccy = sx, 6.5 * u
        gem = [(ccx, ccy - 6.5 * u), (ccx + 4.2 * u, ccy),
               (ccx, ccy + 6.5 * u), (ccx - 4.2 * u, ccy)]
        d.polygon(gem, fill=crystal_colour + (255,))
        d.polygon([gem[0], gem[1], (ccx, ccy)], fill=(255, 255, 255, 235))
        d.line(gem + [gem[0]], fill=(255, 255, 255, 255),
               width=max(2, int(0.6 * u)))
        for ang in (0.4, 1.5, 2.6, 3.8, 5.0):  # sparkle rays
            d.line([ccx + 5.5 * u * math.cos(ang),
                    ccy + 5.5 * u * math.sin(ang),
                    ccx + 9.5 * u * math.cos(ang),
                    ccy + 9.5 * u * math.sin(ang)],
                   fill=crystal_colour + (210,),
                   width=max(2, int(0.7 * u)))
    return img.resize((w, height), Image.LANCZOS)


def traveller(img, cx, base_y, height, back=False, staff=True, flip=False,
              glow=(120, 230, 255), **kw):
    """Paste the traveller with cyan/magenta rim light and a soft shadow."""
    layer = _traveller_layer(height, back=back, staff=staff, flip=flip, **kw)
    # ground shadow
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse(
        [cx - height * .30, base_y - height * .035,
         cx + height * .30, base_y + height * .035], fill=(0, 0, 0, 150))
    sh = sh.filter(ImageFilter.GaussianBlur(14))
    img.paste(sh, (0, 0), sh)
    # rim light: tinted silhouettes peeking from both sides
    alpha = layer.split()[3]
    for dx, colour in [(-7, (70, 220, 255)), (7, (255, 90, 210))]:
        rim = Image.new("RGBA", layer.size, colour + (0,))
        rim.putalpha(alpha.point(lambda a: int(a * 0.85)))
        rim = rim.filter(ImageFilter.GaussianBlur(3))
        img.paste(rim, (int(cx - layer.size[0] / 2) + dx,
                        int(base_y - height)), rim)
    img.paste(layer, (int(cx - layer.size[0] / 2), int(base_y - height)),
              layer)
    if staff:  # halo around the staff crystal
        side = -1 if flip else 1
        gx = cx + side * height * .27
        gy = base_y - height + height * .065
        img = glow_dot(img, gx, gy, height * .085, glow, strength=0.9)
    return img


# ---------------------------------------------------------------- text
def chrome_text(img, text, cy, size, tracking=14, sub=None, sub_size=44):
    """Airbrushed chrome title with a magenta under-glow."""
    font = ImageFont.truetype(FONT_SERIF, size)
    widths = [font.getlength(ch) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    x = (W - total) / 2
    for ch, wd in zip(text, widths):
        md.text((x, cy), ch, font=font, fill=255, anchor="lm")
        x += wd + tracking
    stops = [(255, 255, 255), (170, 225, 255), (70, 110, 190),
             (255, 190, 235), (120, 70, 170), (240, 250, 255)]
    grad = np.zeros((H, W, 3), float)
    y0, y1 = cy - size * .62, cy + size * .62
    ys = np.clip((np.arange(H) - y0) / max(1, y1 - y0), 0, 1)
    for i in range(len(stops) - 1):
        seg = (ys >= i / (len(stops) - 1)) & (ys <= (i + 1) / (len(stops) - 1))
        t = (ys[seg] - i / (len(stops) - 1)) * (len(stops) - 1)
        for ch in range(3):
            grad[seg, :, ch] = stops[i][ch] + \
                (stops[i + 1][ch] - stops[i][ch]) * t[:, None]
    # glow + dark outline for legibility
    glow_layer = Image.new("RGBA", (W, H), (255, 80, 200, 0))
    glow_layer.putalpha(mask.point(lambda a: int(a * 0.75)))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(16))
    img.paste(glow_layer, (0, 0), glow_layer)
    outline = mask.filter(ImageFilter.MaxFilter(9))
    dark = Image.new("RGBA", (W, H), (10, 6, 34, 0))
    dark.putalpha(outline)
    img.paste(dark, (0, 0), dark)
    img.paste(Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), "RGB"),
              (0, 0), mask)
    if sub:
        sfont = ImageFont.truetype(FONT_SANS, sub_size)
        sw = [sfont.getlength(ch) for ch in sub]
        stotal = sum(sw) + 10 * (len(sub) - 1)
        d = ImageDraw.Draw(img, "RGBA")
        x = (W - stotal) / 2
        for ch, wd in zip(sub, sw):
            d.text((x + 2, cy + size * .78 + 2), ch, font=sfont,
                   fill=(8, 4, 30, 220), anchor="lm")
            d.text((x, cy + size * .78), ch, font=sfont,
                   fill=(215, 245, 255, 255), anchor="lm")
            x += wd + 10
    return img


# ---------------------------------------------------------------- scenes
def scene1():
    """Opening: the traveller before a chrome portal ring. Title card."""
    img = vgrad((10, 6, 44), (52, 16, 96), (8, 10, 40))
    img = nebula(img, 11, [(150, 40, 180), (30, 140, 200)], strength=0.8)
    img = stars(img, 12, 380, ymax=1500)
    img = sigil(img, W // 2, 760, 430, colour=(110, 235, 255), alpha=150)
    img = chrome_ring(img, W // 2, 760, 470, 470, width=30)
    img = glow_dot(img, W // 2, 760, 90, (255, 170, 240), strength=0.8)
    img = ridge(img, 1560, 46, (16, 10, 44), seed=13)
    img = ridge(img, 1660, 60, (8, 6, 30), seed=14)
    img = mist(img, 1560, alpha=40)
    img = traveller(img, W // 2, 1780, 880)
    img = chrome_text(img, "ASTRAL AGE", 300, 100,
                      sub="ONE MINUTE OF STAR MAGIC", sub_size=33)
    return img


def scene2():
    """The traveller, small, gazes at a ringed planet from a crystal ridge."""
    img = vgrad((4, 18, 54), (10, 60, 110), (6, 24, 60))
    img = nebula(img, 21, [(20, 130, 190), (90, 60, 200)], strength=0.65)
    img = stars(img, 22, 520, ymax=1400)
    img = planet(img, 690, 620, 300, [(38, 120, 170), (170, 240, 235)],
                 ring=True, seed=23)
    img = glow_dot(img, 180, 300, 46, (255, 220, 170), strength=0.9)
    img = ridge(img, 1400, 70, (16, 44, 92), seed=24)
    for cx, hgt, wd in [(120, 330, 90), (250, 220, 64), (920, 380, 104),
                        (1010, 250, 70)]:
        img = crystal(img, cx, 1560, hgt, wd, hue=(90, 220, 245))
    img = ridge(img, 1540, 44, (10, 30, 70), seed=25)
    img = mist(img, 1480, alpha=52)
    img = traveller(img, 470, 1800, 640, back=True)
    return img


def scene3():
    """Retro striped sun over violet dunes; a chrome triangle gate."""
    img = vgrad((26, 6, 66), (120, 26, 120), (46, 10, 70))
    img = nebula(img, 31, [(200, 60, 160), (90, 40, 190)], strength=0.55)
    img = stars(img, 32, 300, ymax=900)
    # striped retro sun
    sun = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sun)
    cx, cy, r = W // 2, 830, 400
    for i in range(60):
        y0 = cy - r + i * (2 * r / 60)
        col = lerp((255, 226, 130), (255, 70, 170), i / 59)
        sd.rectangle([cx - r, y0, cx + r, y0 + 2 * r / 60 + 1],
                     fill=col + (255,))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    # horizontal slits widening toward the bottom of the sun
    md = ImageDraw.Draw(mask)
    y, gap = cy + 30, 5
    while y < cy + r:
        md.rectangle([cx - r, y, cx + r, y + gap], fill=0)
        y += 46
        gap += 5
    img = screen_draw(img, lambda d: d.ellipse(
        [cx - r, cy - r, cx + r, cy + r], fill=(255, 110, 190, 70)), blur=44)
    img.paste(sun, (0, 0), mask)
    # chrome triangle gate
    tri = [(W // 2, 470), (W // 2 - 360, 1300), (W // 2 + 360, 1300)]
    img = screen_draw(img, lambda d: d.line(
        tri + [tri[0]], fill=(110, 235, 255, 110), width=44), blur=24)
    d = ImageDraw.Draw(img, "RGBA")
    d.line(tri + [tri[0]], fill=(235, 248, 255, 255), width=16)
    d.line(tri + [tri[0]], fill=(120, 180, 235, 255), width=6)
    # dunes
    for base, col, seed in [(1330, (58, 20, 96), 33), (1480, (36, 12, 70), 34),
                            (1640, (18, 7, 44), 35)]:
        rng = random.Random(seed)
        pts = [(-40, H + 40)]
        for x in range(-40, W + 41, 60):
            pts.append((x, base + 54 * math.sin(x / 260 + seed) +
                        rng.uniform(-8, 8)))
        pts.append((W + 40, H + 40))
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(pts, fill=col + (255,))
        img.paste(layer, (0, 0), layer)
    img = traveller(img, 400, 1730, 520, flip=True)
    return img


def scene4():
    """Crystal forest: the traveller walks among giant glowing shards."""
    img = vgrad((6, 30, 52), (16, 84, 96), (8, 34, 58))
    img = nebula(img, 41, [(30, 190, 180), (70, 90, 220)], strength=0.6)
    img = stars(img, 42, 360, ymax=1100)
    img = planet(img, 330, 340, 130, [(60, 160, 190), (200, 250, 240)],
                 ring=False, seed=43)
    back = [(90, 900, 170, (70, 200, 230)), (300, 640, 120, (120, 170, 255)),
            (790, 760, 150, (80, 230, 210)), (990, 980, 190, (100, 190, 255))]
    for cx, hgt, wd, hue in back:
        img = crystal(img, cx, 1580, hgt, wd, hue=hue,
                      lean=random.Random(cx).uniform(-40, 40))
    img = ridge(img, 1520, 40, (7, 30, 52), seed=44)
    img = mist(img, 1470, colour=(150, 255, 235), alpha=42)
    img = traveller(img, 560, 1760, 700)
    for cx, hgt, wd in [(130, 420, 110), (960, 500, 130), (850, 300, 84)]:
        img = crystal(img, cx, 1880, hgt, wd, hue=(130, 245, 225))
    # fireflies / drifting motes
    rng = random.Random(45)
    for _ in range(46):
        img = glow_dot(img, rng.uniform(40, W - 40), rng.uniform(500, 1650),
                       rng.uniform(7, 16), (170, 255, 225), strength=0.55)
    return img


def scene5():
    """The spell: a vast sigil ignites behind the traveller."""
    img = vgrad((22, 4, 54), (84, 14, 110), (16, 6, 48))
    img = nebula(img, 51, [(190, 50, 200), (60, 60, 220)], strength=0.75)
    img = stars(img, 52, 420, ymax=1500)
    img = sigil(img, W // 2, 820, 500, colour=(255, 140, 235), alpha=225,
                spin=0.12)
    img = sigil(img, W // 2, 820, 330, colour=(130, 240, 255), alpha=200,
                spin=-0.2)
    # light beams radiating from the sigil
    def beams(d):
        for k in range(12):
            a = k * math.tau / 12 + 0.26
            d.line([W // 2 + 300 * math.cos(a), 820 + 300 * math.sin(a),
                    W // 2 + 640 * math.cos(a), 820 + 640 * math.sin(a)],
                   fill=(255, 170, 245, 70), width=16)
    img = screen_draw(img, beams, blur=16)
    img = glow_dot(img, W // 2, 820, 120, (255, 200, 250), strength=1.0)
    # floating rock shards
    rng = random.Random(53)
    for _ in range(16):
        x, y, s = rng.uniform(60, W - 60), rng.uniform(300, 1450), \
            rng.uniform(16, 52)
        img = crystal(img, x, y + s, s * 1.9, s * .8,
                      hue=(200, 150, 255))
    img = ridge(img, 1620, 50, (14, 6, 42), seed=54)
    img = mist(img, 1580, colour=(255, 180, 245), alpha=38)
    img = traveller(img, W // 2, 1810, 760)
    return img


def scene6():
    """A chrome star-whale swims the nebula; the traveller watches."""
    img = vgrad((6, 10, 58), (30, 40, 130), (10, 16, 70))
    img = nebula(img, 61, [(80, 120, 240), (190, 70, 210)], strength=0.85)
    img = stars(img, 62, 620, ymax=1650)
    # whale body: layered translucent silhouette with chrome belly lines
    body = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(body)
    # sweeping body curve (head right, tail left-up)
    pts_top, pts_bot = [], []
    for i in range(41):
        t = i / 40
        x = 30 + 880 * t
        y = 760 - 260 * math.sin(t * math.pi * .92) - 60 * t
        thick = 70 + 230 * math.sin(min(1, t * 1.12) * math.pi) ** .75
        pts_top.append((x, y - thick * .55))
        pts_bot.append((x, y + thick * .75))
    bd.polygon(pts_top + pts_bot[::-1], fill=(52, 84, 175, 248))
    # tail fluke
    bd.polygon([(110, 730), (-6, 560), (70, 706), (16, 900), (140, 810)],
               fill=(64, 98, 190, 248))
    # pectoral fin
    bd.polygon([(640, 880), (470, 1150), (730, 920)], fill=(40, 64, 145, 248))
    # chrome belly stripes
    for k in range(7):
        pts = []
        for i in range(41):
            t = i / 40
            x = 90 + 800 * t
            y = 760 - 260 * math.sin(t * math.pi * .92) - 60 * t
            thick = 70 + 230 * math.sin(min(1, t * 1.12) * math.pi) ** .75
            pts.append((x, y + thick * (.18 + .085 * k)))
        bd.line(pts, fill=(190, 235, 255, 150 - k * 16), width=5)
    # glowing spots along the flank
    rng = random.Random(63)
    for _ in range(60):
        t = rng.uniform(.08, .97)
        x = 30 + 880 * t
        y = 760 - 260 * math.sin(t * math.pi * .92) - 60 * t + \
            rng.uniform(-70, 40)
        r = rng.uniform(3, 9)
        bd.ellipse([x - r, y - r, x + r, y + r], fill=(170, 245, 255, 220))
    # eye
    bd.ellipse([800, 548, 846, 594], fill=(255, 255, 255, 255))
    bd.ellipse([812, 560, 834, 582], fill=(20, 30, 90, 255))
    body = body.filter(ImageFilter.GaussianBlur(1.2))
    img = screen_draw(img, lambda d: d.ellipse(
        [60, 380, 1060, 980], fill=(90, 150, 255, 42)), blur=60)
    img.paste(body, (0, 0), body)
    img = glow_dot(img, 824, 576, 30, (190, 245, 255), strength=0.8)
    # small moon + floating rock with the traveller
    img = planet(img, 880, 250, 92, [(150, 160, 210), (240, 245, 255)],
                 ring=False, seed=64)
    rock = [(300, 1560), (430, 1490), (610, 1490), (720, 1580),
            (600, 1720), (470, 1800), (360, 1700)]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(layer)
    rd.polygon(rock, fill=(24, 26, 66, 255))
    rd.line(rock + [rock[0]], fill=(150, 200, 255, 160), width=4)
    img.paste(layer, (0, 0), layer)
    img = crystal(img, 660, 1560, 190, 56, hue=(150, 240, 255))
    img = traveller(img, 500, 1552, 430, back=True)
    return img


def scene7():
    """Chrome temple arches under an eclipse; the traveller ascends."""
    img = vgrad((16, 8, 52), (70, 30, 110), (24, 12, 60))
    img = nebula(img, 71, [(150, 80, 210), (50, 130, 210)], strength=0.6)
    img = stars(img, 72, 460, ymax=1200)
    # eclipse with corona
    img = glow_dot(img, W // 2, 470, 190, (255, 210, 150), strength=1.0)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([W // 2 - 165, 305, W // 2 + 165, 635], fill=(8, 6, 30, 255))
    d.ellipse([W // 2 - 165, 305, W // 2 + 165, 635],
              outline=(255, 230, 190, 255), width=7)
    # receding chrome arches
    for i, (half, top, base, wd) in enumerate([
            (470, 560, 1620, 34), (380, 680, 1620, 28),
            (295, 800, 1620, 22), (215, 915, 1620, 17)]):
        col = lerp((225, 240, 255), (120, 140, 210), i / 3)
        img = screen_draw(img, lambda dd, half=half, top=top, base=base,
                          wd=wd: dd.arc(
            [W // 2 - half, top, W // 2 + half, top + 2 * half],
            start=180, end=360, fill=(120, 210, 255, 80), width=wd + 22),
            blur=18)
        d = ImageDraw.Draw(img, "RGBA")
        d.arc([W // 2 - half, top, W // 2 + half, top + 2 * half],
              start=180, end=360, fill=col + (255,), width=wd)
        d.line([W // 2 - half, top + half, W // 2 - half, base],
               fill=col + (255,), width=wd)
        d.line([W // 2 + half, top + half, W // 2 + half, base],
               fill=col + (255,), width=wd)
    # glowing doorway at the vanishing point
    img = glow_dot(img, W // 2, 1330, 130, (255, 225, 170), strength=1.0)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([W // 2 - 84, 1000, W // 2 + 84, 1500], radius=84,
                        fill=(255, 240, 205, 255))
    d.rounded_rectangle([W // 2 - 84, 1000, W // 2 + 84, 1500], radius=84,
                        outline=(255, 255, 255, 255), width=5)
    # steps
    for i in range(6):
        y = 1500 + i * 62
        half = 150 + i * 62
        d.rectangle([W // 2 - half, y, W // 2 + half, y + 30],
                    fill=(30, 24, 74, 255))
        d.line([W // 2 - half, y, W // 2 + half, y],
               fill=(190, 220, 255, 200), width=4)
    img = ridge(img, 1700, 36, (10, 7, 36), seed=73)
    img = traveller(img, W // 2, 1800, 470, back=True)
    return img


def scene8():
    """Finale: the portal opens on a galaxy; the traveller returns, title."""
    img = vgrad((8, 14, 58), (40, 30, 110), (10, 20, 66))
    img = nebula(img, 81, [(60, 180, 220), (210, 90, 200)], strength=0.8)
    img = stars(img, 82, 520, ymax=1550)
    # galaxy swirl inside the ring
    rng = random.Random(83)
    def swirl(d):
        for arm in range(3):
            for i in range(240):
                t = i / 240
                a = arm * math.tau / 3 + t * 4.4
                r = 26 + t * 360
                x = W // 2 + r * math.cos(a) * 1.0
                y = 800 + r * math.sin(a) * 1.0
                s = 2 + 7 * (1 - t)
                col = lerp((255, 240, 210), (130, 200, 255), t)
                d.ellipse([x - s, y - s, x + s, y + s],
                          fill=col + (int(210 * (1 - t * .6)),))
    img = screen_draw(img, swirl, blur=7)
    img = screen_draw(img, swirl, blur=0)
    img = glow_dot(img, W // 2, 800, 110, (255, 235, 200), strength=1.0)
    img = sigil(img, W // 2, 800, 452, colour=(255, 190, 240), alpha=150,
                spin=0.3)
    img = chrome_ring(img, W // 2, 800, 492, 492, width=30,
                      glow=(255, 170, 230))
    img = ridge(img, 1580, 48, (12, 12, 48), seed=84)
    img = mist(img, 1540, colour=(190, 230, 255), alpha=40)
    img = traveller(img, W // 2, 1800, 820)
    img = chrome_text(img, "ASTRAL AGE", 262, 100,
                      sub="THE JOURNEY BEGINS", sub_size=36)
    return img


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8]


# ---------------------------------------------------------------- audio
def synth_audio(path, seconds=40.6, rate=44100):
    """Original synth-pad score: slow chords, plucked arpeggio, soft bass."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    left = np.zeros(n)
    right = np.zeros(n)

    def freq(midi):
        return 440.0 * 2 ** ((midi - 69) / 12)

    def add(signal, start, dur, gain=1.0, pan=0.0):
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
                add(wave_ * env * trem, start, dur, gain=0.052, pan=pan)
        # root bass, one octave under the chord
        f = freq(chord[0] - 12)
        bass = np.sin(2 * np.pi * f * tt) + \
            0.3 * np.sin(4 * np.pi * f * tt)
        add(bass * env, start, dur, gain=0.16, pan=0.0)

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
        add(pluck, start, dur, gain=gain, pan=pan)
        add(pluck, start + step * 1.5, dur, gain=gain * 0.38, pan=-pan)
        start += step
        k += 1

    # high shimmer
    shimmer = np.sin(2 * np.pi * freq(86) * t) * \
        (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t)) ** 2
    add(shimmer, 0, seconds, gain=0.012, pan=0.3)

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
        print(f"scene {i + 1}/8 drawn")
    audio = os.path.join(BUILD, "score.wav")
    synth_audio(audio)
    print("score synthesised")

    seg, fade = 5.6, 0.6           # 8 scenes, crossfades every 5 s
    pans = [  # (x expr, y expr) slow drifts across the upscaled frame
        ("108", "240-96*t/5.6"), ("216*t/5.6", "150"),
        ("216-216*t/5.6", "230"), ("60+96*t/5.6", "192"),
        ("108", "300-180*t/5.6"), ("216*t/5.6", "192"),
        ("108", "90+150*t/5.6"), ("108", "144+96*t/5.6"),
    ]
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
    for path in scene_files:
        cmd += ["-loop", "1", "-framerate", "30", "-t", str(seg),
                "-i", path]
    cmd += ["-i", audio]
    filters = []
    for i, (x, y) in enumerate(pans):
        filters.append(
            f"[{i}:v]scale=1296:2304,crop=1080:1920:x='{x}':y='{y}',"
            f"eq=saturation=1.07,vignette=PI/5.2,setsar=1,fps=30[v{i}]")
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
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-shortest",
            "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True)
    print(out_path)
    return out_path


if __name__ == "__main__":
    build()
