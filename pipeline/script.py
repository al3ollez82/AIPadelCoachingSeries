import json


def write(ep):
    lines = json.loads((ep["build"] / "narration.json").read_text())
    stamp = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
    o = [ep["brand"]["name"], f"{ep['brand']['series']} - EPISODE {ep['number']:02d}: {ep['title'].upper()}",
         f"Running time {ep['duration']:.0f} s. Narrator: AI voice '{ep['brand']['narrator']['voice']}' (not a clone of any real person).", ""]
    for i, (s, l) in enumerate(zip(ep["scenes"], lines), 1):
        o += [f"SCENE {i} - {s['id'].upper()}  ({stamp(s['start'])} to {stamp(s['start'] + s['duration'])})",
              f"Narration ({stamp(l['start'])} to {stamp(l['end'])}): \"{l['text']}\"", "On-screen text:"]
        for t in s.get("titles", []):
            if t["kind"] == "opener":
                o += [f"  {ep['brand']['name']}", "  " + " ".join(t["lines"]), f"  {t['tag']}"]
            elif t["kind"] == "step":
                o.append(f"  {t['number']}. " + " ".join(t["lines"]))
            else:
                o += [f"  {ep['brand']['name']}", f"  {t['tagline']}", f"  {t['cta']}"]
        o += [f"  (callout) {g['text']}" for x in s["shots"] for g in x.get("graphics", []) if g["kind"] == "label"]
        o.append("")
    dst = ep["out"] / ep["files"]["script"]
    dst.write_text("\n".join(o))
    return dst
