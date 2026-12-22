#!/usr/bin/env python3
"""Build an episode: python3 produce.py ep01_bandeja [audio|video|cover|script|qc ...]"""
import sys
from pipeline import audio, cover, qc, render, script
from pipeline.config import load

if __name__ == "__main__":
    name, steps = sys.argv[1], sys.argv[2:] or ["audio", "video", "cover", "script", "qc"]
    ep = load(name)
    if "audio" in steps:
        audio.narrate(ep)
        audio.mix(ep)
    if "video" in steps:
        print(render.video(name))
    if "cover" in steps:
        print(cover.cover(name))
    if "script" in steps:
        print(script.write(ep))
    if "qc" in steps and not qc.run(name):
        sys.exit(1)
