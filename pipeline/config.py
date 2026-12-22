from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load(episode):
    """Load an episode folder's episode.yaml together with the shared brand."""
    folder = ROOT / "episodes" / episode
    ep = yaml.safe_load((folder / "episode.yaml").read_text())
    ep["brand"] = yaml.safe_load((ROOT / "brand/brand.yaml").read_text())
    ep["build"] = ROOT / "build" / episode
    ep["out"] = ROOT / "output" / episode
    ep["build"].mkdir(parents=True, exist_ok=True)
    ep["out"].mkdir(parents=True, exist_ok=True)
    t = 0.0
    for scene in ep["scenes"]:
        scene["start"] = t
        t += scene["duration"]
        used = sum(s["duration"] for s in scene["shots"])
        if abs(used - scene["duration"]) > 1e-6:
            raise ValueError(f"{scene['id']}: shots last {used}s, scene is {scene['duration']}s")
    ep["duration"] = t
    return ep
