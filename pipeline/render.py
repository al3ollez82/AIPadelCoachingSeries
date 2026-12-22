"""Turns an episode into frames: shots, transitions, titles, subtitles and finishing."""
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from .config import load, ROOT
from .draw import W, H, disc, ease, glow_line, out, put, window, font
from .shots import KINDS


class Episode:
    def __init__(self, name):
        self.ep = load(name)
        self.b = self.ep["brand"]
        self.fps = self.ep["fps"]
        self.timeline = []
        for scene in self.ep["scenes"]:
            t = scene["start"]
            for s in scene["shots"]:
                self.timeline.append({"start": t, "end": t + s["duration"], "s": s, "scene": scene})
                t += s["duration"]
        self.live = {}
        p = self.ep["build"] / "narration.json"
        self.captions = captions(json.loads(p.read_text())) if p.exists() else []
        y, x = np.mgrid[0:H, 0:W].astype("float32")
        r = np.hypot((x - W / 2) / W, (y - H / 2) / H)
        top = 0.30 * np.clip(1 - y / 520, 0, 1)
        low = 0.42 * np.clip((y - 1180) / 420, 0, 1)
        v = np.clip(1 - 0.75 * np.clip(r - 0.38, 0, 1) - np.maximum(top, low), 0, 1)
        self.vignette = cv2.merge([(v * 255).astype("uint8")] * 3)
        rng = np.random.default_rng(7)
        g = [cv2.GaussianBlur(rng.normal(0, 4, (H, W)).astype("float32"), (0, 0), 0.7) for _ in range(5)]
        self.grain = [(cv2.merge([np.clip(a, 0, 40).astype("uint8")] * 3),
                       cv2.merge([np.clip(-a, 0, 40).astype("uint8")] * 3)) for a in g]
        self.dust = rng.random((46, 5))
        x = np.arange(256) / 255
        # gentle filmic contrast curve
        self.curve = (np.clip(x + 0.055 * np.sin((x - 0.5) * 2 * np.pi), 0, 1) * 255).astype("uint8")

    def shot(self, i):
        if i not in self.live:
            for k in [k for k in self.live if k < i - 1]:
                del self.live[k]
            s = self.timeline[i]["s"]
            self.live[i] = KINDS[s["type"]](s, self.b, self.ep.get("photos", {}))
        return self.live[i]

    def picture(self, i, t):
        return self.shot(i).frame(min(max(t - self.timeline[i]["start"], 0), self.shot(i).d))

    def frame(self, n):
        t = n / self.fps
        i = next(k for k, e in enumerate(self.timeline) if t < e["end"] - 1e-6 or k == len(self.timeline) - 1)
        e = self.timeline[i]
        img = self.picture(i, t)
        tr, u = e["s"].get("transition", {"kind": "cut"}), t - e["start"]
        d = tr.get("duration", 0.3)
        if i and u < d:
            if tr["kind"] == "dissolve":
                k = ease(u / d)
                img = cv2.addWeighted(self.picture(i - 1, self.timeline[i - 1]["end"]), 1 - k, img, k, 0)
            elif tr["kind"] == "whip":       # incoming picture slides in with motion blur
                k = (1 - u / d) ** 2
                img = cv2.warpAffine(img, np.array([[1, 0, W * 0.32 * k], [0, 1, 0.0]]), (W, H), borderMode=cv2.BORDER_REFLECT)
                img = cv2.blur(img, (max(1, int(260 * k)), 1))
            elif tr["kind"] == "flash":
                img = cv2.convertScaleAbs(img, alpha=1 + 0.9 * (1 - u / d) ** 2, beta=55 * (1 - u / d) ** 2)
        self.air(img, t)
        img = cv2.LUT(cv2.multiply(img, self.vignette, scale=1 / 255), self.curve)
        plus, minus = self.grain[n % 5]
        img = cv2.subtract(cv2.add(img, plus), minus)
        self.titles(img, t, e["scene"])
        self.subtitle(img, t)
        return img

    def air(self, img, t):
        """Slow dust in the floodlights gives still photographs a sense of moving air."""
        small = np.zeros((H // 4, W // 4), "uint8")
        for x, y, z, p, s in self.dust:
            q = (int(((x + 0.012 * np.sin(t * 0.7 + p * 9)) % 1) * W / 4), int(((y - t * 0.018 * (0.4 + z)) % 1) * H / 4))
            cv2.circle(small, q, 1 + int(z * 2.6), int(60 + 70 * np.sin(t * (0.6 + s) + p * 6) ** 2), -1, cv2.LINE_AA)
        a = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.6), (W, H))
        cv2.add(img, cv2.merge([cv2.convertScaleAbs(a, alpha=k) for k in (0.42, 0.4, 0.38)]), img)

    def titles(self, img, t, scene):
        c, f = self.b["colors"], self.b["fonts"]
        u, d = t - scene["start"], scene["duration"]
        for o in scene.get("titles", []):
            k = window(u, o["at"], o.get("until", d + 1), 0.22)
            if not k:
                continue
            v = out((u - o["at"]) / 0.5)
            if o["kind"] == "opener":
                wordmark(img, self.b, W / 2, 250, 0.62, k)
                size = fit(o["lines"], f["display"], 960, 300)
                y = 860
                for j, l in enumerate(o["lines"]):
                    w = out((u - o["at"] - 0.09 * j) / 0.45)
                    put(img, l, f["display"], size, c["paper"], W / 2, y + 60 * (1 - w), k * w, "c")
                    y += int(size * 0.90)
                w = out((u - o["at"] - 0.3) / 0.45)
                pill(img, o["tag"], self.b, W / 2, y + 28, k * w)
            elif o["kind"] == "step":
                wordmark(img, self.b, W / 2, 150, 0.36, k)
                n = str(o["number"])
                put(img, n, f["display"], 190, c["ball"], 70 - 40 * (1 - v), 232, k)
                nw = font_w(n, f["display"], 190)
                y = 262
                for l in o["lines"]:
                    put(img, l, f["display"], 88, c["paper"], 70 + nw + 30 + 40 * (1 - v), y, k)
                    y += 80
            elif o["kind"] == "end":
                shade = cv2.convertScaleAbs(img, alpha=1 - 0.62 * k)
                img[:] = shade
                wordmark(img, self.b, W / 2, 600, 1.0, k, reveal=(u - o["at"]) / 0.9)
                w = out((u - o["at"] - 0.55) / 0.5)
                put(img, o["tagline"], f["bold"], 74, c["paper"], W / 2, 985 + 24 * (1 - w), k * w, "c", 2)
                pill(img, o["cta"], self.b, W / 2, 1155, k * out((u - o["at"] - 0.95) / 0.5))

    def subtitle(self, img, t):
        c, f = self.b["colors"], self.b["fonts"]["bold"]
        for words in self.captions:
            if words[0][1] - 0.05 <= t < words[-1][2]:
                size, gap = 70, 17
                ws = [font_w(w, f, size) for w, _, _ in words]
                x = (W - sum(ws) - gap * (len(ws) - 1)) / 2
                for (w, a, b), ww in zip(words, ws):
                    put(img, w, f, size, c["ball"] if a <= t < b else c["paper"], x, 1425, 1.0)
                    x += ww + gap
                return


def font_w(s, path, size):
    return font(path, size).getlength(s)


def fit(lines, path, width, size):
    return int(min(size, *(size * width / font_w(l, path, size) for l in lines)))


def pill(img, s, b, x, y, k):
    if k <= 0:
        return
    w = font_w(s, b["fonts"]["display"], 62) + 3 * (len(s) - 1)
    glow_line(img, [(x - w / 2, y + 38), (x + w / 2, y + 38)], b["colors"]["ball"], 88, k, False)
    put(img, s, b["fonts"]["display"], 62, b["colors"]["ink"], x, y, k, "c", 3, False)


def wordmark(img, b, x, y, scale, k, reveal=1.0):
    """The brand name set in type, or the official logo once brand.yaml names one."""
    if b.get("logo"):
        lg = cv2.imread(str(ROOT / b["logo"]), cv2.IMREAD_UNCHANGED)
        h = int(260 * scale)
        lg = cv2.resize(lg, (int(lg.shape[1] * h / lg.shape[0]), h), interpolation=cv2.INTER_AREA)
        from .draw import paste
        paste(img, (lg[..., :3] * (lg[..., 3:] / 255.0)).astype("uint8"), lg[..., 3], x - lg.shape[1] / 2, y, k)
        return
    f, c = b["fonts"], b["colors"]
    r = out(reveal)
    big, small = int(168 * scale), int(74 * scale)
    a, z = b["name_lines"]
    put(img, a, f["display"], big, c["paper"], x, y, k * r, "c", int(24 * scale * (1 - r)))
    tw = font_w(z, f["bold"], small) + int(26 * scale) * (len(z) - 1)
    yy = y + big * 1.16
    put(img, z, f["bold"], small, c["ball"], x, yy, k * r, "c", int(26 * scale))
    full = font_w(a, f["display"], big) / 2
    ly = yy + small * 0.64
    for s in (-1, 1):
        p = x + s * (tw / 2 + 24 * scale)
        glow_line(img, [(p, ly), (p + s * (full - tw / 2 - 24 * scale) * r, ly)], c["ball"], max(2, int(5 * scale)), k, False)


def captions(lines, limit=22):
    """Group words into short single-line subtitles, breaking at punctuation."""
    res = []
    for l in lines:
        cur = []
        for w in l["words"]:
            if cur and (len(" ".join(x[0] for x in cur)) + 1 + len(w[0]) > limit or cur[-1][0][-1] in ".,?!"):
                res.append(cur)
                cur = []
            cur.append(w)
        res.append(cur)
    return res


def _chunk(name, a, b, path):
    cv2.setNumThreads(1)
    e = Episode(name)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(e.fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "12M", "-bufsize", "24M",
                          "-pix_fmt", "yuv420p", "-profile:v", "high", "-colorspace", "bt709", "-color_primaries", "bt709",
                          "-color_trc", "bt709", "-threads", "2", path], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(e.frame(n).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    return path


def video(name, workers=4):
    ep = load(name)
    total = round(ep["duration"] * ep["fps"])
    # split on shot boundaries so no shot is prepared twice
    cuts, t = [0], 0
    for scene in ep["scenes"]:
        for s in scene["shots"]:
            t += s["duration"]
            cuts.append(round(t * ep["fps"]))
    jobs = [(name, a, b, str(ep["build"] / f"part{i:02d}.mp4")) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_chunk, *zip(*jobs)))
    lst = ep["build"] / "parts.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    dst = ep["out"] / ep["files"]["video"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", ep["build"] / "mix.wav",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-t", str(total / ep["fps"]),
                    "-movflags", "+faststart", "-metadata", f"title={ep['title']}", dst], check=True)
    return dst
