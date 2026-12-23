#!/usr/bin/env python3
"""The Cat Clearly Did Not Knock Over That Mug.

A stdlib-only, deterministic square illustration: an orange tabby sits
upright beside a toppled coffee mug, one paw still raised, eyes wide and
glancing innocently away while coffee spreads across the table.
Rendered at 2x with scanline shapes, box-downsampled to 1024x1024 PNG.
"""
import math
import os
import struct
import zlib

S = 2                 # supersampling factor
OUT = 1024
N = OUT * S
buf = bytearray(N * N * 3)


def clamp(v):
    return 0 if v < 0 else 255 if v > 255 else int(v)


def span(y, x0, x1, col, alpha=255):
    """Fill one horizontal span (internal pixel coords)."""
    if y < 0 or y >= N:
        return
    x0 = max(0, int(math.ceil(x0)))
    x1 = min(N - 1, int(math.floor(x1)))
    if x1 < x0:
        return
    base = (y * N + x0) * 3
    w = x1 - x0 + 1
    if alpha >= 255:
        buf[base:base + w * 3] = bytes(col) * w
    else:
        a = alpha / 255.0
        ia = 1.0 - a
        r, g, b = col
        for i in range(base, base + w * 3, 3):
            buf[i] = int(buf[i] * ia + r * a)
            buf[i + 1] = int(buf[i + 1] * ia + g * a)
            buf[i + 2] = int(buf[i + 2] * ia + b * a)


def ellipse(cx, cy, rx, ry, col, alpha=255, rot=0.0):
    cx, cy, rx, ry = cx * S, cy * S, rx * S, ry * S
    if rot == 0.0:
        for y in range(int(cy - ry), int(cy + ry) + 1):
            t = (y - cy) / ry
            if abs(t) > 1:
                continue
            dx = rx * math.sqrt(1 - t * t)
            span(y, cx - dx, cx + dx, col, alpha)
        return
    c, s = math.cos(rot), math.sin(rot)
    ext = math.sqrt((rx * c) ** 2 + (ry * s) ** 2)
    exty = math.sqrt((rx * s) ** 2 + (ry * c) ** 2)
    # (u/rx)^2 + (v/ry)^2 <= 1, u = c*dx + s*dy, v = -s*dx + c*dy
    A = (c / rx) ** 2 + (s / ry) ** 2
    for y in range(int(cy - exty), int(cy + exty) + 1):
        dy = y - cy
        B = 2 * dy * (c * s / rx ** 2 - s * c / ry ** 2)
        C = (s * dy / rx) ** 2 + (c * dy / ry) ** 2 - 1
        disc = B * B - 4 * A * C
        if disc < 0:
            continue
        sq = math.sqrt(disc)
        span(y, cx + (-B - sq) / (2 * A), cx + (-B + sq) / (2 * A), col, alpha)


def ring(cx, cy, rx, ry, thick, col, alpha=255, rot=0.0, a0=None, a1=None):
    """Ellipse outline; optional angular window (radians, image coords)."""
    steps = 220
    for i in range(steps + 1):
        t = i / steps
        ang = 2 * math.pi * t
        if a0 is not None:
            # normalise into [a0, a0+2pi)
            a = ang
            while a < a0:
                a += 2 * math.pi
            if a > a1:
                continue
        x = cx + rx * math.cos(ang)
        y = cy + ry * math.sin(ang)
        if rot:
            xr = cx + (x - cx) * math.cos(rot) - (y - cy) * math.sin(rot)
            yr = cy + (x - cx) * math.sin(rot) + (y - cy) * math.cos(rot)
            x, y = xr, yr
        ellipse(x, y, thick / 2, thick / 2, col, alpha)


def polygon(pts, col, alpha=255):
    p = [(x * S, y * S) for x, y in pts]
    ys = [q[1] for q in p]
    for y in range(int(min(ys)), int(max(ys)) + 1):
        xs = []
        for i in range(len(p)):
            x1, y1 = p[i]
            x2, y2 = p[(i + 1) % len(p)]
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        xs.sort()
        for i in range(0, len(xs) - 1, 2):
            span(y, xs[i], xs[i + 1], col, alpha)


def capsule(x1, y1, x2, y2, r, col, alpha=255):
    dx, dy = x2 - x1, y2 - y1
    ln = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / ln * r, dx / ln * r
    polygon([(x1 + nx, y1 + ny), (x2 + nx, y2 + ny),
             (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)], col, alpha)
    ellipse(x1, y1, r, r, col, alpha)
    ellipse(x2, y2, r, r, col, alpha)


def curve(pts, r, col, alpha=255):
    """Thick polyline through points (Catmull-Rom sampled)."""
    ext = [pts[0]] + list(pts) + [pts[-1]]
    prev = None
    for i in range(len(ext) - 3):
        p0, p1, p2, p3 = ext[i:i + 4]
        for j in range(25):
            t = j / 25.0
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            if prev is not None:
                capsule(prev[0], prev[1], x, y, r, col, alpha)
            prev = (x, y)


def bez(p0, p1, p2, p3, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        pts.append((u ** 3 * p0[0] + 3 * u * u * t * p1[0] +
                    3 * u * t * t * p2[0] + t ** 3 * p3[0],
                    u ** 3 * p0[1] + 3 * u * u * t * p1[1] +
                    3 * u * t * t * p2[1] + t ** 3 * p3[1]))
    return pts


def blob(cx, cy, rx, ry, wobble, col, alpha=255, seed=0.0):
    pts = []
    for i in range(72):
        a = 2 * math.pi * i / 72
        k = 1 + wobble * math.sin(3 * a + seed) + 0.6 * wobble * math.sin(5 * a + seed * 2)
        pts.append((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)))
    polygon(pts, col, alpha)


# ---- palette -------------------------------------------------------------
INK = (74, 44, 32)
WALL_T, WALL_B = (255, 236, 205), (250, 211, 168)
TABLE_T, TABLE_B = (183, 118, 70), (133, 80, 45)
CAT = (242, 150, 66)
CAT_D = (214, 112, 42)
CAT_L = (255, 196, 120)
CREAM = (255, 240, 218)
PINK = (244, 141, 141)
COFFEE = (92, 52, 30)
COFFEE_D = (66, 36, 20)
MUG = (38, 150, 158)
MUG_D = (24, 112, 122)
MUG_L = (110, 205, 208)


def background():
    for y in range(N):
        fy = y / S
        if fy < 706:
            t = fy / 706
            col = tuple(clamp(WALL_T[i] + (WALL_B[i] - WALL_T[i]) * t) for i in range(3))
        else:
            t = (fy - 706) / 318
            col = tuple(clamp(TABLE_T[i] + (TABLE_B[i] - TABLE_T[i]) * t) for i in range(3))
        span(y, 0, N - 1, col)
    # soft halo behind the cat so the silhouette pops
    ellipse(398, 430, 352, 372, (255, 246, 224), 34)
    ellipse(398, 430, 300, 322, (255, 250, 235), 30)
    # sunbeam from top right
    polygon([(1024, 0), (1024, 330), (560, 706), (300, 706)], (255, 255, 240), 46)
    # framed fish picture, top right — quiet kitchen joke, kept small
    polygon([(806, 78), (958, 78), (958, 212), (806, 212)], (146, 92, 58))
    polygon([(820, 92), (944, 92), (944, 198), (820, 198)], (255, 248, 230))
    ellipse(872, 145, 42, 20, (120, 180, 190))
    polygon([(906, 145), (934, 124), (934, 166)], (120, 180, 190))
    ellipse(852, 139, 5, 5, INK)
    # hanging plant, top left corner
    capsule(70, 0, 70, 66, 4, (120, 90, 60))
    polygon([(28, 66), (112, 66), (96, 122), (44, 122)], (196, 96, 70))
    for (x, y, r, a) in [(46, 58, 26, -0.7), (72, 40, 30, -0.2), (98, 56, 26, 0.5),
                         (58, 74, 22, -1.1), (88, 76, 22, 1.0)]:
        ellipse(x, y, r, r * 0.45, (96, 160, 96), 255, a)
    # table edge + plank seams
    polygon([(0, 700), (1024, 700), (1024, 716), (0, 716)], (205, 140, 88))
    for x in (150, 390, 640, 870):
        capsule(x, 722, x - 46, 1024, 3, (110, 64, 36), 90)
    capsule(0, 852, 1024, 838, 3, (110, 64, 36), 60)


def spill():
    # shadow, then the glossy puddle spreading toward the viewer
    blob(752, 884, 292, 88, 0.10, (90, 50, 28), 80, 1.3)
    blob(752, 872, 284, 84, 0.10, (104, 60, 34), 255, 1.3)
    blob(724, 862, 230, 62, 0.12, (124, 76, 44), 255, 2.6)
    blob(660, 846, 144, 38, 0.14, (104, 60, 34), 255, 0.4)
    # glossy highlights
    ellipse(640, 838, 88, 15, (196, 140, 96), 150, -0.08)
    ellipse(846, 884, 104, 17, (196, 140, 96), 130, -0.05)
    ellipse(756, 910, 60, 10, (210, 158, 110), 110, 0.04)
    # runnels + droplets flung clear of the puddle
    capsule(560, 884, 452, 908, 13, COFFEE)
    for (x, y, rx, ry) in [(430, 916, 20, 11), (972, 772, 17, 10), (516, 806, 14, 8),
                           (930, 924, 22, 12), (606, 956, 16, 9), (986, 856, 13, 8),
                           (470, 852, 11, 7)]:
        ellipse(x, y, rx, ry, COFFEE)
        ellipse(x - rx * 0.3, y - ry * 0.35, rx * 0.38, ry * 0.34, (196, 140, 96), 160)
    # a perfect paw print pressed into the spill — the smoking gun
    px, py = 806, 896
    ellipse(px, py + 18, 30, 22, (232, 190, 144), 240)
    for (dx, dy) in [(-38, -8), (-13, -22), (13, -22), (38, -8)]:
        ellipse(px + dx, py + dy, 12, 15, (232, 190, 144), 240)


def mug():
    # Toppled mug lying on its side, mouth tipped toward the spill (lower
    # left), handle kicked up at the back. Body axis runs up-right.
    cx, cy, rot = 792, 712, -0.42          # centre, tilt of the body axis
    # contact shadow
    ellipse(cx + 8, cy + 96, 168, 34, (90, 50, 28), 110)
    # handle: fat ring behind/above the body, only the loop shows
    ring(cx + 128, cy - 66, 62, 78, 30, MUG_D, 255, rot)
    ring(cx + 128, cy - 66, 62, 78, 17, MUG, 255, rot)
    # body: rounded barrel via layered rotated ellipses + quad
    c, s = math.cos(rot), math.sin(rot)

    def pt(u, v):
        return (cx + u * c - v * s, cy + u * s + v * c)
    body = [pt(-118, -84), pt(96, -92), pt(122, -40), pt(122, 44),
            pt(96, 92), pt(-118, 84)]
    polygon([pt(-124, -90), pt(102, -98), pt(130, -42), pt(130, 48),
             pt(102, 98), pt(-124, 90)], MUG_D)
    polygon(body, MUG)
    # shading bands along the barrel
    polygon([pt(-118, 30), pt(118, 22), pt(122, 44), pt(96, 92), pt(-118, 84)], MUG_D, 120)
    polygon([pt(-118, -84), pt(96, -92), pt(112, -66), pt(-104, -58)], MUG_L, 150)
    # base cap at the far end
    ellipse(*pt(112, 0), 26, 88, MUG_D, 255, rot)
    ellipse(*pt(108, 0), 20, 78, MUG, 255, rot)
    # paw-print motif printed on the mug
    mx, my = pt(6, 2)
    ellipse(mx, my + 14, 24, 18, CREAM, 235)
    for (dx, dy) in [(-30, -6), (-10, -18), (11, -18), (30, -6)]:
        ellipse(mx + dx, my + dy, 10, 13, CREAM, 235)
    # mouth: dark rim ellipse, coffee surface inside, tilted to viewer
    mx, my = pt(-118, 0)
    ellipse(mx, my, 44, 90, MUG_D, 255, rot)
    ellipse(mx - 3, my, 36, 80, CREAM, 255, rot)
    ellipse(mx - 5, my + 6, 29, 68, COFFEE_D, 255, rot)
    ellipse(mx - 12, my - 26, 10, 24, (150, 98, 60), 200, rot)
    # coffee still pouring from the lip into the puddle
    lipx, lipy = pt(-128, 52)
    curve([(lipx, lipy), (lipx - 26, lipy + 52), (lipx - 34, lipy + 104)],
          13, COFFEE)
    ellipse(lipx - 36, lipy + 112, 30, 13, COFFEE)
    # splash crown where the stream lands
    for (dx, dy, r) in [(-34, -16, 8), (-12, -26, 9), (14, -24, 8), (34, -12, 7)]:
        ellipse(lipx - 36 + dx, lipy + 104 + dy, r, r * 1.5, COFFEE)


def cat():
    cx = 392
    # ground shadow
    ellipse(cx + 6, 884, 238, 42, (90, 50, 28), 105)
    # tail sweeping round the front, tip resting by the spill
    curve([(cx - 178, 812), (cx - 238, 872), (cx - 120, 916), (cx + 40, 922),
           (cx + 168, 896)], 34, INK)
    curve([(cx - 178, 812), (cx - 238, 872), (cx - 120, 916), (cx + 40, 922),
           (cx + 168, 896)], 27, CAT)
    for (x, y) in [(cx - 196, 884), (cx - 96, 912), (cx + 22, 920)]:
        capsule(x, y - 24, x + 8, y + 24, 9, CAT_D)
    # coffee-dipped tail tip
    ellipse(cx + 176, 892, 34, 27, COFFEE, 255, -0.35)
    ellipse(cx + 162, 880, 16, 10, (150, 98, 60), 180, -0.35)

    # body: upright pear
    body = (bez((cx - 62, 492), (cx - 196, 560), (cx - 216, 760), (cx - 188, 866)) +
            bez((cx - 188, 866), (cx - 90, 902), (cx + 110, 902), (cx + 190, 862)) +
            bez((cx + 190, 862), (cx + 222, 740), (cx + 196, 556), (cx + 66, 492)) +
            bez((cx + 66, 492), (cx + 10, 466), (cx - 12, 466), (cx - 62, 492)))
    polygon([(x + (x - cx) * 0.035, y + (y - 680) * 0.03) for x, y in body], INK)
    polygon(body, CAT)
    # haunches + cream chest
    ellipse(cx - 150, 796, 82, 96, CAT, 255, 0.25)
    ellipse(cx + 152, 796, 82, 96, CAT, 255, -0.25)
    ellipse(cx, 700, 104, 168, CREAM)
    ellipse(cx, 640, 88, 120, (255, 248, 232))
    # flank stripes
    for side in (-1, 1):
        for i, yy in enumerate((600, 656, 712)):
            capsule(cx + side * 168, yy, cx + side * 128, yy + 16, 10, CAT_D, 200)
    # planted front leg + paw (the well-behaved one)
    capsule(cx - 66, 700, cx - 70, 856, 40, INK)
    capsule(cx - 66, 700, cx - 70, 856, 33, CAT)
    ellipse(cx - 70, 872, 52, 30, INK)
    ellipse(cx - 70, 868, 46, 26, CAT_L)
    for dx in (-18, 0, 18):
        capsule(cx - 70 + dx, 852, cx - 70 + dx, 874, 4, CAT_D)
    ellipse(cx + 150, 884, 58, 28, INK)
    ellipse(cx + 150, 880, 52, 24, CAT_L)
    for dx in (-20, 0, 20):
        capsule(cx + 150 + dx, 864, cx + 150 + dx, 886, 4, CAT_D)

    # raised arm reaching toward the mug — caught in the act
    capsule(cx + 118, 636, cx + 238, 540, 42, INK)
    capsule(cx + 118, 636, cx + 238, 540, 35, CAT)
    capsule(cx + 196, 576, cx + 224, 548, 12, CAT_D, 200)
    # raised paw, pads to the viewer
    px, py = cx + 262, 520
    ellipse(px, py, 56, 62, INK, 255, -0.3)
    ellipse(px, py, 49, 55, CAT_L, 255, -0.3)
    ellipse(px + 2, py + 18, 24, 19, PINK)
    for (dx, dy) in [(-32, -14), (-11, -28), (12, -28), (32, -12)]:
        ellipse(px + dx, py + dy, 11, 14, PINK)
    # one incriminating coffee drip falling from the raised paw
    ellipse(px + 30, py + 66, 9, 14, COFFEE)
    ellipse(px + 30, py + 50, 5, 8, COFFEE)
    ellipse(px + 26, py + 62, 3, 5, (196, 140, 96), 200)

    # ears
    for side in (-1, 1):
        ex = cx + side * 128
        polygon([(ex - 66, 268), (ex + side * 6, 96), (ex + 72, 236)], INK)
        polygon([(ex - 54, 258), (ex + side * 4, 118), (ex + 60, 230)], CAT)
        polygon([(ex - 30, 244), (ex + side * 2, 152), (ex + 36, 224)], PINK)
    # head
    ellipse(cx, 352, 196, 176, INK)
    ellipse(cx, 352, 188, 168, CAT)
    ellipse(cx - 118, 430, 74, 58, CAT, 255, 0.4)
    ellipse(cx + 118, 430, 74, 58, CAT, 255, -0.4)
    # muzzle
    ellipse(cx, 446, 96, 66, CREAM)
    ellipse(cx - 52, 438, 52, 42, (255, 248, 232))
    ellipse(cx + 52, 438, 52, 42, (255, 248, 232))
    # forehead stripes
    for dx, ln in [(-64, 44), (-22, 56), (22, 56), (64, 44)]:
        capsule(cx + dx, 196, cx + dx * 0.92, 196 + ln, 10, CAT_D, 210)
    for side in (-1, 1):
        capsule(cx + side * 168, 372, cx + side * 128, 384, 9, CAT_D, 200)
        capsule(cx + side * 162, 414, cx + side * 124, 420, 9, CAT_D, 200)
    # blush
    ellipse(cx - 132, 442, 34, 18, PINK, 110, 0.15)
    ellipse(cx + 132, 442, 34, 18, PINK, 110, -0.15)

    # THE EYES: huge, wide, glancing up and away from the mug
    for side in (-1, 1):
        ex, ey = cx + side * 82, 348
        ellipse(ex, ey, 57, 66, INK)
        ellipse(ex, ey, 51, 60, (255, 255, 252))
        # iris + pupil pushed up-left, away from the evidence
        ellipse(ex - 17, ey - 20, 30, 36, (84, 168, 96))
        ellipse(ex - 17, ey - 20, 30, 36, (84, 168, 96))
        ring(ex - 17, ey - 20, 30, 36, 7, (46, 110, 62))
        ellipse(ex - 18, ey - 21, 15, 22, (28, 24, 26))
        ellipse(ex - 26, ey - 34, 9, 11, (255, 255, 255))
        ellipse(ex - 8, ey - 8, 5, 6, (255, 255, 255), 220)
        # raised innocent brows
        curve([(ex - 44, ey - 88), (ex - 14, ey - 104), (ex + 26, ey - 100)],
              8, (140, 76, 36))
    # nose + tiny whistling 'o' mouth, off to the innocent side
    polygon([(cx - 20, 424), (cx + 20, 424), (cx, 448)], (232, 104, 116))
    ellipse(cx - 6, 430, 7, 4, (255, 190, 196), 200, -0.3)
    ring(cx - 34, 474, 15, 17, 7, INK)
    capsule(cx, 448, cx - 8, 464, 5, INK)
    # whiskers
    for side in (-1, 1):
        for dy, tilt in [(-16, -22), (2, -4), (20, 14)]:
            capsule(cx + side * 66, 442 + dy, cx + side * 196, 442 + dy + tilt,
                    4, (255, 250, 240), 210)
    # a single small sparkle of pure, unbothered innocence by one ear
    sx, sy = cx - 226, 286
    polygon([(sx, sy - 30), (sx + 8, sy - 8), (sx + 30, sy), (sx + 8, sy + 8),
             (sx, sy + 30), (sx - 8, sy + 8), (sx - 30, sy), (sx - 8, sy - 8)],
            (255, 214, 110))


def vignette():
    # a whisper of warmth along the bottom edge, nothing that draws arcs
    polygon([(0, 972), (1024, 972), (1024, 1024), (0, 1024)], (110, 62, 32), 36)


def render():
    background()
    spill()
    mug()
    cat()
    vignette()
    # box downsample 2x -> 1024
    raw = bytearray()
    for y in range(OUT):
        raw.append(0)
        r0 = (2 * y) * N * 3
        r1 = (2 * y + 1) * N * 3
        for x in range(OUT):
            i0 = r0 + 6 * x
            i1 = r1 + 6 * x
            raw.append((buf[i0] + buf[i0 + 3] + buf[i1] + buf[i1 + 3]) >> 2)
            raw.append((buf[i0 + 1] + buf[i0 + 4] + buf[i1 + 1] + buf[i1 + 4]) >> 2)
            raw.append((buf[i0 + 2] + buf[i0 + 5] + buf[i1 + 2] + buf[i1 + 5]) >> 2)
    return bytes(raw)


def png(raw):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", OUT, OUT, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
            chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    data = png(render())
    with open(os.path.join(out_dir, "entry.png"), "wb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
