"""Automatic checks on the finished files. Prints one line per check; exits non-zero on a failure."""
import difflib
import json
import re
import subprocess
import sys
import cv2
import numpy as np
from .audio import recognise
from .config import load


def run(name):
    ep = load(name)
    v = ep["out"] / ep["files"]["video"]
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", v],
                                  capture_output=True, text=True, check=True).stdout)
    vs = next(s for s in p["streams"] if s["codec_type"] == "video")
    au = next(s for s in p["streams"] if s["codec_type"] == "audio")
    r = []
    ok = lambda what, good, got: r.append((what, bool(good), got))
    ok("resolution 1080x1920", (vs["width"], vs["height"]) == (1080, 1920), f"{vs['width']}x{vs['height']}")
    ok("H.264 yuv420p", vs["codec_name"] == "h264" and vs["pix_fmt"] == "yuv420p", f"{vs['codec_name']} {vs['pix_fmt']}")
    ok("AAC audio", au["codec_name"] == "aac", f"{au['codec_name']} {au['sample_rate']} Hz")
    dur = float(p["format"]["duration"])
    ok("30-45 seconds", 30 <= dur <= 45, f"{dur:.2f} s")
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", v, "-vf", "blackdetect=d=0.03:pic_th=0.995:pix_th=0.04,cropdetect=24:2:0",
                          "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    ok("every frame decodes", f"frame= {round(dur * ep['fps'])}" in log.replace("frame=", "frame= ").replace("  ", " ")
       and "Error" not in log, f"{vs['nb_frames']} frames")
    ok("no black frames", "black_start" not in log, len(re.findall("black_start", log)))
    cap = cv2.VideoCapture(str(v))
    edge = np.zeros(4)
    while True:
        good, f = cap.read()
        if not good:
            break
        edge = np.maximum(edge, [f[:4].mean(), f[-4:].mean(), f[:, :4].mean(), f[:, -4:].mean()])
    ok("no black borders", edge.min() > 12, "brightest edge means " + ", ".join(f"{e:.0f}" for e in edge))
    lufs = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", log)[-1])
    peak = float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", log)[-1])
    ok("loudness near -14 LUFS", abs(lufs + 14) < 1.5 and peak < -0.5, f"{lufs} LUFS, peak {peak} dBFS")
    # can a speech recogniser understand the narration through the finished mix?
    a = subprocess.run(["ffmpeg", "-v", "error", "-i", v, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout
    a = np.frombuffer(a, "float32")
    norm = lambda s: re.sub(r"[^a-z' ]", "", s.lower()).split()
    hits = n = 0
    heard = []
    for l in json.loads((ep["build"] / "narration.json").read_text()):
        h = " ".join(w for w, _ in recognise(a[int(max(0, l["start"] - .2) * 16000):int((l["end"] + .3) * 16000)], 16000))
        w = norm(l["text"])
        hits += sum(m.size for m in difflib.SequenceMatcher(None, w, norm(h), False).get_matching_blocks())
        n += len(w)
        heard.append(h)
    ok("narration understood in the mix", hits / n > 0.85, f"{hits}/{n} words | " + " / ".join(heard))
    c = cv2.imread(str(ep["out"] / ep["files"]["cover"]))
    ok("cover 1080x1920", c is not None and c.shape == (1920, 1080, 3), None if c is None else c.shape)
    for what, good, got in r:
        print("PASS" if good else "FAIL", what, "-", got)
    return all(g for _, g, _ in r)


if __name__ == "__main__":
    sys.exit(not run(sys.argv[1]))
