"""Narration, word timings, sound effects and the final mix. Everything runs locally."""
import difflib
import json
import re
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt
from .config import ROOT

SR = 48000


def narrate(ep):
    from kokoro_onnx import Kokoro
    n = ep["brand"]["narrator"]
    k = Kokoro(str(ROOT / "assets/models/kokoro-v1.0.onnx"), str(ROOT / "assets/models/voices-v1.0.bin"))
    track = np.zeros(int(ep["duration"] * SR), "float32")
    lines = []
    for scene in ep["scenes"]:
        nar = scene["narration"]
        ph = k.tokenizer.phonemize(nar["text"], n["lang"])
        for a, b in n.get("lexicon", {}).items():
            ph = ph.replace(a, b)
        wav, sr = k.create(ph, voice=n["voice"], speed=nar.get("speed", n["speed"]), lang=n["lang"], is_phonemes=True)
        wav = wav[np.argmax(np.abs(wav) > 0.01):]
        start = scene["start"] + nar["at"]
        end = start + len(wav) / sr
        limit = scene["start"] + scene["duration"]
        if end > limit:
            raise ValueError(f"{scene['id']}: narration ends at {end:.2f}s, scene ends at {limit:.2f}s")
        words = align(nar["text"], wav, sr)
        lines.append({"scene": scene["id"], "text": nar["text"], "start": start, "end": end,
                      "words": [[w, a + start, b + start] for w, a, b in words]})
        up = resample_poly(wav, SR // 1000, sr // 1000).astype("float32")
        i = int(start * SR)
        track[i:i + len(up)] += up
    sf.write(ep["build"] / "narration.wav", track, SR)
    (ep["build"] / "narration.json").write_text(json.dumps(lines, indent=1))
    return lines


_asr = None


def recognise(wav, sr):
    """Speech recognition: gives word start times, and lets QC check the narration is intelligible."""
    global _asr
    if _asr is None:
        import sherpa_onnx
        d = ROOT / "assets/models/sherpa-onnx-zipformer-small-en-2023-06-26"
        f = lambda p: str(d / f"{p}-epoch-99-avg-1.onnx")
        _asr = sherpa_onnx.OfflineRecognizer.from_transducer(f("encoder"), f("decoder"), f("joiner"),
                                                            str(d / "tokens.txt"), num_threads=4)
    s = _asr.create_stream()
    s.accept_waveform(sr, wav.astype("float32"))
    _asr.decode_stream(s)
    out = []
    for tok, t in zip(s.result.tokens, s.result.timestamps):
        if tok[0] in " ▁" or not out:
            out.append([tok.strip(" ▁"), t])
        else:
            out[-1][0] += tok
    return out


def align(text, wav, sr):
    norm = lambda w: re.sub(r"[^a-z']", "", w.lower())
    script = text.split()
    heard = recognise(wav, sr)
    t = [None] * len(script)
    m = difflib.SequenceMatcher(None, [norm(w) for w in script], [norm(w) for w, _ in heard], False)
    for a, b, size in m.get_matching_blocks():
        for i in range(size):
            t[a + i] = heard[b + i][1]
    total = len(wav) / sr
    t[0] = 0.0
    for i in range(1, len(t)):               # a word cannot start with the one before it
        if t[i] is not None and t[i] < 0.08:
            t[i] = None
    known = [i for i, v in enumerate(t) if v is not None] + [len(script)]
    t.append(total)
    for a, b in zip(known, known[1:]):       # spread unmatched words by length
        lens = np.cumsum([len(w) + 1 for w in script[a:b]])
        for i in range(a + 1, b):
            t[i] = t[a] + (t[b] - t[a]) * lens[i - a - 1] / lens[-1]
    return [(w, float(t[i]), float(t[i + 1])) for i, w in enumerate(script)]


def _band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def _whoosh(d=0.55, seed=1):
    n = int(d * SR)
    x = np.random.default_rng(seed).normal(size=n)
    p = np.linspace(0, 1, n)
    return (_band(x, 250, 1400) * (1 - p) + _band(x, 900, 6000) * p) * np.sin(np.pi * p ** 1.6) ** 2 * 0.5


def _boom(d=1.4):
    t = np.arange(int(d * SR)) / SR
    return np.sin(2 * np.pi * (38 * t + 14 * (1 - np.exp(-t * 9)))) * np.exp(-t * 3.4) * 0.8


def _load(path, start=0.0, dur=None):
    x, sr = sf.read(ROOT / path, always_2d=True)
    a = int(start * sr)
    x = x[a:a + int(dur * sr)] if dur else x[a:]
    x = resample_poly(x, SR // 100, sr // 100) if sr != SR else x
    return x if x.shape[1] == 2 else np.repeat(x[:, :1], 2, 1)


def mix(ep):
    n = int(ep["duration"] * SR)
    voice, _ = sf.read(ep["build"] / "narration.wav")
    # presence lift, then gentle compression
    voice = sosfilt(butter(2, 80, "high", fs=SR, output="sos"), voice) + 0.18 * _band(voice, 2500, 6500)
    env = np.sqrt(sosfilt(butter(1, 12, fs=SR, output="sos"), voice ** 2).clip(1e-9))
    voice = voice * np.minimum(1, (0.09 / env.clip(1e-4)) ** 0.35)
    voice *= 0.13 / np.sqrt((voice[np.abs(voice) > 0.01] ** 2).mean())
    m = ep["music"]
    music = np.zeros((n, 2))
    seg = _load(m["src"], m["start"], ep["duration"])[:n]
    music[:len(seg)] = seg
    speaking = np.zeros(n)
    for l in json.loads((ep["build"] / "narration.json").read_text()):
        speaking[int(max(0, l["start"] - 0.15) * SR):int((l["end"] + 0.2) * SR)] = 1
    duck = sosfilt(butter(1, 2.5, fs=SR, output="sos"), speaking).clip(0, 1)
    music *= (m["gain"] * (1 - duck * (1 - m["duck"])))[:, None]
    fade = int(0.35 * SR)
    music[-fade:] *= np.linspace(1, 0, fade)[:, None]
    fx = np.zeros((n, 2))
    for i, e in enumerate(sfx_events(ep)):
        if e["kind"] == "whoosh":
            s = np.repeat(_whoosh(seed=i)[:, None], 2, 1)
        elif e["kind"] == "boom":
            s = np.repeat(_boom()[:, None], 2, 1)
        else:
            c = ep["sfx"][e["kind"]]
            s = _load(c["src"], c["start"], c["duration"])
            s = s / np.abs(s).max()
            s[-SR // 50:] *= np.linspace(1, 0, SR // 50)[:, None]
        a = max(0, int(e["at"] * SR))
        s = s[:n - a] * e.get("gain", 0.5)
        fx[a:a + len(s)] += s
    out = np.tanh((voice[:, None] + music + fx) * 0.95)
    raw = ep["build"] / "mix_raw.wav"
    sf.write(raw, out, SR)
    # two-pass loudness normalisation
    f = "loudnorm=I=-14:TP=-1.5:LRA=9"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", raw, "-af", f + ":print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    j = json.loads(r[r.rindex("{"):])
    f += (f":measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
          f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-af", f, "-ar", str(SR), ep["build"] / "mix.wav"], check=True)


def sfx_events(ep):
    for scene in ep["scenes"]:
        for e in scene.get("sfx", []):
            yield {**e, "at": scene["start"] + e["at"]}
