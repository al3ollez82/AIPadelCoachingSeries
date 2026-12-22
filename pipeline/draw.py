"""Small drawing kit: easing, cached text sprites, alpha compositing and glowing lines."""
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .config import ROOT

W, H = 1080, 1920
AA = 4  # fractional bits for sub-pixel cv2 drawing


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def out(x):
    return 1 - (1 - min(max(x, 0.0), 1.0)) ** 3


def window(t, a, b, fade=0.25):
    """0..1 presence of something visible from a to b."""
    return min(ease((t - a) / fade), ease((b - t) / fade)) if a <= t <= b else 0.0


@lru_cache(512)
def font(path, size):
    return ImageFont.truetype(str(ROOT / path), size)


@lru_cache(512)
def text(s, path, size, color, tracking=0, shadow=True):
    """Premultiplied text sprite (rgb BGR uint8, alpha uint8) with a soft shadow."""
    f = font(path, size)
    widths = [f.getlength(c) for c in s]
    w = int(f.getlength(s) if not tracking else sum(widths) + tracking * (len(s) - 1)) + 1
    asc, desc = f.getmetrics()
    pad = max(6, size // 4)
    m = Image.new("L", (w + 2 * pad, asc + desc + 2 * pad))
    d = ImageDraw.Draw(m)
    if tracking:
        x = pad
        for c, cw in zip(s, widths):
            d.text((x, pad), c, 255, f)
            x += cw + tracking
    else:
        d.text((pad, pad), s, 255, f)
    a = np.asarray(m).astype("float32") / 255
    sh = np.zeros_like(a)
    if shadow:
        sh = np.minimum(cv2.GaussianBlur(a, (0, 0), size / 9) * 0.8, 0.7)
    alpha = a + sh * (1 - a)
    rgb = a[..., None] * np.array(color[::-1], "float32")
    return rgb.astype("uint8"), (alpha * 255).astype("uint8"), pad


def paste(img, rgb, alpha, x, y, k=1.0):
    """Composite a premultiplied sprite at (x, y) with opacity k."""
    if k <= 0.003:
        return
    x, y = int(round(x)), int(round(y))
    h, w = alpha.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    s = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = img[y0:y1, x0:x1]
    a = cv2.merge([alpha[s]] * 3)
    if k < 1:
        a = cv2.convertScaleAbs(a, alpha=k)
        c = cv2.convertScaleAbs(rgb[s], alpha=k)
    else:
        c = rgb[s]
    img[y0:y1, x0:x1] = cv2.add(cv2.multiply(roi, 255 - a, scale=1 / 255), c)


def put(img, s, path, size, color, x, y, k=1.0, anchor="l", tracking=0, shadow=True):
    """Draw text whose cap line starts at y. anchor: l, c or r."""
    rgb, a, pad = text(s, path, size, tuple(color), tracking, shadow)
    w = a.shape[1] - 2 * pad
    x -= {"l": 0, "c": w / 2, "r": w}[anchor]
    paste(img, rgb, a, x - pad, y - pad, k)
    return w


def pts(p):
    return np.round(np.asarray(p, "float64") * (1 << AA)).astype("int32").reshape(-1, 1, 2)


def glow_line(img, p, color, width=5, k=1.0, glow=True):
    """Anti-aliased polyline with a soft glow, blended with opacity k."""
    if k <= 0.003 or len(p) < 2:
        return
    p = np.asarray(p, "float64")
    m = 40
    x0, y0 = np.maximum(np.floor(p.min(0)) - m, 0).astype(int)
    x1, y1 = np.minimum(np.ceil(p.max(0)) + m, (W, H)).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    a = np.zeros((y1 - y0, x1 - x0), "uint8")
    cv2.polylines(a, [pts(p - (x0, y0))], False, 255, width, cv2.LINE_AA, AA)
    _blend(img, a, color, x0, y0, k, glow)


def disc(img, c, r, color, k=1.0, thickness=-1, glow=True):
    if k <= 0.003:
        return
    m = int(r + 44)
    x0, y0 = max(int(c[0]) - m, 0), max(int(c[1]) - m, 0)
    x1, y1 = min(int(c[0]) + m, W), min(int(c[1]) + m, H)
    if x1 <= x0 or y1 <= y0:
        return
    a = np.zeros((y1 - y0, x1 - x0), "uint8")
    q = pts([(c[0] - x0, c[1] - y0)])[0, 0]
    cv2.circle(a, tuple(int(v) for v in q), int(r * (1 << AA)), 255, thickness, cv2.LINE_AA, AA)
    _blend(img, a, color, x0, y0, k, glow)


def polygon(img, p, color, k):
    a = np.zeros((H, W), "uint8")
    cv2.fillPoly(a, [pts(p)], 255, cv2.LINE_AA, AA)
    _blend(img, a, color, 0, 0, k, False)


def _blend(img, a, color, x0, y0, k, glow):
    h, w = a.shape
    if glow:
        small = cv2.resize(a, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
        g = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.5), (w, h))
        a = cv2.max(a, cv2.convertScaleAbs(g, alpha=0.75))
    a = cv2.merge([cv2.convertScaleAbs(a, alpha=k)] * 3)
    roi = img[y0:y0 + h, x0:x0 + w]
    c = np.empty_like(roi)
    c[:] = color[::-1]
    img[y0:y0 + h, x0:x0 + w] = cv2.add(cv2.multiply(roi, 255 - a, scale=1 / 255), cv2.multiply(c, a, scale=1 / 255))
