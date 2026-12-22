"""Shot types. Each class turns its YAML settings into frames; frame(t) takes seconds into the shot."""
import subprocess
import cv2
import numpy as np
from .config import ROOT
from .draw import W, H, disc, ease, font, glow_line, out, polygon, put, window
from . import masks


def lerp(a, b, k):
    return np.asarray(a, "float64") * (1 - k) + np.asarray(b, "float64") * k


def grade(img, g):
    """Per-shot grade: saturation, gain, gamma and a tint for black-and-white sources."""
    if g.get("saturation", 1) != 1:
        grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        img = cv2.addWeighted(img, g["saturation"], grey, 1 - g["saturation"], 0)
    x = np.arange(256) / 255.0
    lut = np.stack([np.clip(x ** g.get("gamma", 1) * g.get("gain", 1) * c, 0, 1)
                    for c in g.get("tint", [1, 1, 1])[::-1]], -1)
    return cv2.LUT(img, (lut * 255).astype("uint8")[None])


class Shot:
    def __init__(self, s, brand):
        self.s, self.brand, self.d = s, brand, s["duration"]
        self.c = brand["colors"]

    def progress(self, t):
        # mostly linear so the camera is already moving on the cut, slightly eased at the end
        x = t / self.d
        return 0.65 * x + 0.35 * out(x)

    def overlays(self, img, t, project):
        """Coaching graphics, given in source coordinates so they stick to the player."""
        for o in self.s.get("graphics", []):
            a, b = o.get("at", 0), o.get("until", self.d + 1)
            k = window(t, a, b, 0.2)
            if not k:
                continue
            col = self.c[o.get("color", "ball")]
            grow = out((t - a) / o.get("draw", 0.45))
            if o["kind"] == "line":
                p = project(o["points"])
                p = np.array([p[0], p[0] + (p[1] - p[0]) * grow])
                glow_line(img, p, col, 7, k)
                for q in p:
                    disc(img, q, 11, col, k)
            elif o["kind"] == "ring":
                p = project([o["center"], [o["center"][0] + o["radius"], o["center"][1]]])
                r = np.hypot(*(p[1] - p[0]))
                disc(img, p[0], r * (1.6 - 0.6 * grow), col, k * grow, 5)
            elif o["kind"] == "arc":
                p0, p1, p2 = (np.array(v, float) for v in o["points"])
                u = np.linspace(0, grow, 40)[:, None]
                p = project((1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u ** 2 * p2)
                for i in range(0, len(p) - 1, 2):
                    glow_line(img, p[i:i + 2], col, 7, k * (0.25 + 0.75 * i / len(p)))
                disc(img, p[-1], o.get("ball", 15), self.c["ball"], k)
            elif o["kind"] == "label":
                self._label(img, o, project, k, grow)

    def _label(self, img, o, project, k, grow):
        """Callout on a dark plate with a ball-coloured edge, optionally pointing at something."""
        f, size = self.brand["fonts"]["bold"], 62
        w = font(f, size).getlength(o["text"])
        x = o["pos"][0] - {"l": 0, "c": w / 2 + 22, "r": w + 44}[o.get("anchor", "l")]
        y = o["pos"][1] + 14 * (1 - grow)
        if "point" in o:
            q = project([o["point"]])[0]
            start = np.array([np.clip(q[0], x + 12, x + w + 32), y + (84 if q[1] > y else 0)])
            tip = start + (q - start) * grow
            glow_line(img, [start, tip], self.c["ball"], 5, k)
            disc(img, tip, 9, self.c["ball"], k)
        glow_line(img, [(x + 7, y + 42), (x + w + 37, y + 42)], self.c["ink"], 84, k * 0.82, False)
        glow_line(img, [(x - 32, y + 2), (x - 32, y + 82)], self.c["ball"], 8, k, False)
        put(img, o["text"], f, size, self.c["paper"], x + 22, y + 4, k, shadow=False)


class Photo(Shot):
    """A still photo with depth: the player is lifted off the court and moves separately from it."""

    def __init__(self, s, brand, photos):
        super().__init__(s, brand)
        p = photos[s["photo"]]
        im = cv2.imread(str(ROOT / p["src"]))
        im = grade(im, {**p.get("grade", {}), **s.get("grade", {})})
        self.im, self.fg = im, None
        self.anchor = np.array(p.get("feet", [im.shape[1] / 2, im.shape[0]]), float)
        self.ball = p.get("ball")
        if "mask" in p:
            masks.build(p)
            m = cv2.imread(str(ROOT / p["mask"]), 0)
            for poly in p.get("add_polygons", []):
                e = np.zeros_like(m)
                cv2.fillPoly(e, [cv2.convexHull(np.array(poly, "int32"))], 255)
                m = cv2.max(m, cv2.GaussianBlur(e, (0, 0), 4))
            hole = cv2.dilate((m > 20).astype("uint8"), np.ones((41, 41)))
            if self.ball:
                x, y, r = self.ball
                self.sprite = self._cut_ball(im, x, y, r)
                cv2.circle(hole, (x, y), int(r * 1.15), 1, -1)
            q = [v // 4 for v in im.shape[1::-1]]
            fill = cv2.inpaint(cv2.resize(im, q, interpolation=cv2.INTER_AREA),
                               cv2.resize(hole, q, interpolation=cv2.INTER_NEAREST), 5, cv2.INPAINT_TELEA)
            fill = cv2.resize(fill, im.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            soft = cv2.GaussianBlur(hole * 255, (0, 0), 5)[..., None].astype("uint16")
            bg = ((im * (255 - soft) + fill * soft) // 255).astype("uint8")
            blur = s.get("background_blur", 0)
            if blur:
                small = cv2.resize(bg, q, interpolation=cv2.INTER_AREA)
                bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), blur / 4), im.shape[1::-1])
            self.im = bg
            a = m[..., None].astype("uint16")
            self.fg = np.dstack([(im * a // 255).astype("uint8"), m])

    @staticmethod
    def _cut_ball(im, x, y, r):
        crop = im[y - r:y + r, x - r:x + r]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        a = cv2.inRange(hsv, (25, 70, 70), (50, 255, 255))
        a = cv2.GaussianBlur(cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9))), (0, 0), 2)
        return np.dstack([(crop * (a[..., None] / 255.0)).astype("uint8"), a])

    def matrix(self, view, extra=1.0):
        cx, cy, w = view
        z = W / w
        ax, ay = self.anchor
        return np.array([[z * extra, 0, W / 2 - z * cx + z * ax * (1 - extra)],
                         [0, z * extra, H / 2 - z * cy + z * ay * (1 - extra)]])

    def frame(self, t):
        k = self.progress(t)
        v = lerp(self.s["camera"][0], self.s["camera"][1], k)
        img = cv2.warpAffine(self.im, self.matrix(v), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        M = self.matrix(v)
        if self.fg is not None:
            M = self.matrix(v, 1 + self.s.get("depth", 0.03) * k)
            f = cv2.warpAffine(self.fg, M, (W, H), flags=cv2.INTER_CUBIC)
            img = cv2.add(cv2.multiply(img, cv2.merge([255 - f[..., 3]] * 3), scale=1 / 255), f[..., :3])
        if self.ball:
            self._ball(img, t, M)
        project = lambda p: np.asarray(p, float) @ M[:, :2].T + M[:, 2]
        self.overlays(img, t, project)
        return img

    def _ball(self, img, t, M):
        """Slow-motion arrival of the photographed ball, easing to the exact spot the camera caught it."""
        b = self.s.get("ball_arrival")
        x, y, r = self.ball
        off, size = np.zeros(2), 1.0
        if b:
            u = max(0.0, 1 - t / b["duration"])
            off = np.array([b["from"][0] * u, b["from"][1] * (0.55 * u + 0.45 * u * u)])
            size += b.get("grow", 0) * u     # nearer the camera when it starts
        T = M.copy()
        T[:, :2] *= size
        T[:, 2] += M[:, :2] @ (np.array([x - r * size, y - r * size]) + off)
        f = cv2.warpAffine(self.sprite, T, (W, H), flags=cv2.INTER_CUBIC)
        img[:] = cv2.add(cv2.multiply(img, cv2.merge([255 - f[..., 3]] * 3), scale=1 / 255), f[..., :3])


class Footage(Shot):
    """Real video, reframed to vertical with optional rotation, speed change and court graphics."""

    def __init__(self, s, brand, _):
        super().__init__(s, brand)
        src = str(ROOT / s["src"])
        cap = cv2.VideoCapture(src)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(3)), int(cap.get(4))
        cap.release()
        # decode once, already reframed, so frame(t) is cheap
        view = s["view"]                     # centre x, y and width in source pixels
        z, a = W / view[2], np.deg2rad(s.get("rotate", 0))
        R = z * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.M = np.hstack([R, (np.array([W / 2, H / 2]) - R @ np.array(view[:2], float))[:, None]])
        n = int(np.ceil(self.d * s.get("speed", 1) * self.fps)) + 2
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(s.get("in", 0)), "-i", src, "-frames:v", str(n),
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        self.frames = []
        while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
            f = cv2.warpAffine(np.frombuffer(b, "uint8").reshape(h, w, 3), self.M, (W, H), flags=cv2.INTER_AREA
                               if z < 0.7 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            self.frames.append(grade(f, s.get("grade", {})))
        p.wait()
        if len(self.frames) < 2:
            raise RuntimeError(f"no frames decoded from {src}")

    def frame(self, t):
        x = min(t * self.s.get("speed", 1) * self.fps, len(self.frames) - 1.001)
        i, f = int(x), x % 1
        img = cv2.addWeighted(self.frames[i], 1 - f, self.frames[i + 1], f, 0)
        z = 1 + self.s.get("push", 0.05) * self.progress(t)
        Z = np.array([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]])
        img = cv2.warpAffine(img, Z, (W, H), flags=cv2.INTER_LINEAR)
        flat = lambda p: (np.asarray(p, float) @ self.M[:, :2].T + self.M[:, 2]) @ Z[:, :2].T + Z[:, 2]
        if "court" in self.s:                # court metres -> source pixels -> screen
            c = self.s["court"]
            Hm = cv2.getPerspectiveTransform(np.float32(c["metres"]), np.float32(c["pixels"]))
            on = lambda p: flat(cv2.perspectiveTransform(np.float64(p).reshape(-1, 1, 2), Hm.astype("float64"))[:, 0])
            for zone in self.s.get("zones", []):
                k = ease((t - zone["at"]) / 0.4)
                if k > 0:
                    x0, y0, x1, y1 = zone["rect"]
                    q = on([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
                    polygon(img, q, self.c["ball"], k * (0.24 + 0.06 * np.sin(t * 5)))
                    glow_line(img, q, self.c["ball"], 5, k)
            for a in self.s.get("arrows", []):
                k = out((t - a["at"]) / a.get("draw", 0.8))
                if k > 0:
                    q = on(lerp(a["from"], a["to"], 0) + np.linspace(0, k, 24)[:, None] * (np.array(a["to"]) - a["from"]))
                    glow_line(img, q, self.c["paper"], 9)
                    d = q[-1] - q[-6]
                    d = d / max(np.hypot(*d), 1e-6) * 34
                    nrm = np.array([-d[1], d[0]]) * 0.75
                    glow_line(img, [q[-1] - d + nrm, q[-1], q[-1] - d - nrm], self.c["paper"], 9)
        self.overlays(img, t, flat)
        return img


class Court(Shot):
    """Tactical board: a regulation 20 x 10 m padel court in true perspective with a ball flight."""

    def __init__(self, s, brand, _):
        super().__init__(s, brand)
        ppm = 60
        g = np.zeros((20 * ppm, 10 * ppm, 3), "uint8")
        g[:] = (178, 66, 12)
        rng = np.random.default_rng(4)
        n = cv2.GaussianBlur(rng.normal(0, 1, g.shape[:2]).astype("float32"), (0, 0), 1.1) * 26
        n += cv2.resize(rng.normal(0, 1, (40, 20)).astype("float32"), g.shape[1::-1], interpolation=cv2.INTER_CUBIC) * 6
        g = np.clip(g + n[..., None], 0, 255).astype("uint8")
        white, lw = (245, 245, 240), 4
        Y = lambda m: int((20 - m) * ppm)    # texture row for a distance from the near back wall
        for m in (3.05, 16.95):              # service lines sit 6.95 m from the net
            cv2.line(g, (0, Y(m)), (10 * ppm, Y(m)), white, lw)
        cv2.line(g, (5 * ppm, Y(3.05)), (5 * ppm, Y(16.95)), white, lw)
        # pools of light from the floodlights
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype("float32") / ppm
        l = sum(np.exp(-((xx - a) ** 2 + (yy - b) ** 2) / 22) for a in (1, 9) for b in (5, 15))
        self.ground = np.clip(g * (0.42 + 0.75 * l / l.max())[..., None], 0, 255).astype("uint8")
        self.tex2m = np.array([[1 / ppm, 0, 0], [0, -1 / ppm, 20], [0, 0, 1]])

    def camera(self, k):
        e, l = lerp(*self.s["eye"], k), lerp(*self.s["look"], k)
        f = (l - e) / np.linalg.norm(l - e)
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        R = np.stack([r, -np.cross(r, f), f])
        K = np.array([[self.s["focal"], 0, W / 2], [0, self.s["focal"], H / 2], [0, 0, 1.0]])
        self.P = K @ np.hstack([R, (-R @ e)[:, None]])

    def proj(self, p):
        q = np.c_[np.asarray(p, float).reshape(-1, 3), np.ones(np.size(p) // 3)] @ self.P.T
        return q[:, :2] / np.maximum(q[:, 2:], 1e-3)

    def flight(self, n=80):
        """Contact, a parabola to the bounce, then a low rebound toward the glass."""
        a, b, c = (np.array(self.s["ball"][k], float) for k in ("contact", "bounce", "after"))
        u = np.linspace(0, 1, n)[:, None]
        one = a + (b - a) * u
        one[:, 2] += 4 * self.s["ball"]["lift"] * (u * (1 - u))[:, 0]
        two = b + (c - b) * u[: n // 3] * 3
        w = np.linspace(0, 1, n // 3)
        two[:, 2] = c[2] * (1 - (1 - w) ** 2)
        return np.vstack([one, two]), n

    def frame(self, t):
        self.camera(self.progress(t))
        G = self.P[:, [0, 1, 3]] @ self.tex2m
        img = np.empty((H, W, 3), "uint8")
        img[:] = np.linspace([34, 18, 8], [16, 8, 4], H)[:, None].astype("uint8")
        ground = cv2.warpPerspective(self.ground, G, (W, H), flags=cv2.INTER_AREA)
        on = cv2.warpPerspective(np.full(self.ground.shape[:2], 255, "uint8"), G, (W, H))
        img = cv2.add(cv2.multiply(img, cv2.merge([255 - on] * 3), scale=1 / 255), ground)
        steel, glass = (120, 140, 170), (150, 190, 235)

        def wall(p, k=0.07):
            polygon(img, self.proj(p), glass, k)

        def post(a, b, w=4, k=0.8):
            glow_line(img, self.proj([a, b]), steel, w, k, False)
        wall([[0, 20, 0], [10, 20, 0], [10, 20, 3], [0, 20, 3]], 0.11)
        for x in range(0, 11, 2):
            post([x, 20, 0], [x, 20, 4])
        for z in (3, 4):
            post([0, 20, z], [10, 20, z])
        for x in (0, 10):
            wall([[x, 16, 0], [x, 20, 0], [x, 20, 3], [x, 16, 3]])
            for y in (10, 12, 14, 16, 18):
                post([x, y, 0], [x, y, 3 if y < 16 else 4], 3)
            post([x, 10, 3], [x, 20, 3], 3)
        for zone in self.s.get("zones", []):
            k = ease((t - zone["at"]) / 0.4)
            if k > 0:
                x0, y0, x1, y1 = zone["rect"]
                q = self.proj([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], [x0, y0, 0]])
                polygon(img, q, self.c["ball"], k * (0.30 + 0.08 * np.sin(t * 5)))
                glow_line(img, q, self.c["ball"], 5, k)
        # net: 0.88 m at the centre, 0.92 m at the posts
        top = lambda x: 0.88 + 0.04 * abs(x - 5) / 5
        for x in np.arange(0, 10.01, 0.25):
            glow_line(img, self.proj([[x, 10, 0], [x, 10, top(x)]]), (150, 160, 180), 1, 0.45, False)
        for z in np.arange(0.12, 0.85, 0.12):
            glow_line(img, self.proj([[0, 10, z], [10, 10, z]]), (150, 160, 180), 1, 0.45, False)
        glow_line(img, self.proj([[x, 10, top(x)] for x in (0, 5, 10)]), self.c["paper"], 9, 1, False)
        for pl in self.s.get("players", []):
            for i, r in enumerate((0.55, 0.32)):
                th = np.linspace(0, 2 * np.pi, 40)
                q = self.proj(np.c_[pl["at"][0] + r * np.cos(th), pl["at"][1] + r * np.sin(th), 0 * th])
                col = self.c[pl.get("color", "paper")]
                (polygon(img, q, col, 0.85) if i else glow_line(img, q, col, 5))
        # ball flight with a ground shadow so height reads correctly
        path, n = self.flight()
        b = self.s["ball"]
        x = (t - b["at"]) / b["duration"] * (n - 1)
        if x > 0:
            i = min(x, len(path) - 1.001)
            now = path[int(i)] + (path[int(i) + 1] - path[int(i)]) * (i % 1)
            trail = np.vstack([path[:int(i) + 1], now])
            glow_line(img, self.proj(trail * [1, 1, 0]), (0, 0, 0), 5, 0.35, False)
            scr = self.proj(trail)
            for a in range(0, len(scr) - 1, 4):
                glow_line(img, scr[a:a + 5], self.c["ball"], 6, 0.35 + 0.65 * a / len(scr))
            if x > n:
                r = min((x - n) / 25, 1)
                th = np.linspace(0, 2 * np.pi, 40)
                hit = path[n - 1]
                glow_line(img, self.proj(np.c_[hit[0] + r * np.cos(th), hit[1] + r * np.sin(th), 0 * th]),
                          self.c["paper"], 5, 1 - r * 0.8)
            disc(img, scr[-1], 14, self.c["ball"])
        self.overlays(img, t, lambda p: self.proj(p))
        return img


KINDS = {"photo": Photo, "footage": Footage, "court": Court}
