"""Instagram cover. All text sits inside the central 3:4 area that the profile grid keeps."""
import cv2
import numpy as np
from .draw import W, H, put
from .render import Episode, fit, pill, wordmark
from .shots import Photo


def cover(name):
    e = Episode(name)
    c, b = e.ep["cover"], e.b
    f, col = b["fonts"], b["colors"]
    shot = Photo({"photo": c["photo"], "duration": 1, "depth": 0, "background_blur": 7,
                  "camera": [c["camera"], c["camera"]]}, b, e.ep["photos"])
    img = shot.frame(0)
    y = np.arange(H, dtype="float32")
    fade = 1 - 0.78 * np.clip((y - 1080) / 420, 0, 1) - 0.35 * np.clip(1 - y / 560, 0, 1)
    img = cv2.multiply(img, cv2.merge([np.repeat((fade * 255).astype("uint8")[:, None], W, 1)] * 3), scale=1 / 255)
    img = cv2.LUT(img, e.curve)
    wordmark(img, b, W / 2, 300, 0.72, 1.0)
    size = fit(c["lines"], f["display"], 940, 300)
    y = 1130
    for l in c["lines"]:
        put(img, l, f["display"], size, col["paper"], W / 2, y, 1.0, "c")
        y += int(size * 0.9)
    pill(img, c["tag"], b, W / 2, y + 40, 1.0)
    dst = e.ep["out"] / e.ep["files"]["cover"]
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dst
