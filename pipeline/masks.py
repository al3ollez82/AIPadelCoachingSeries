"""Cut the player out of a photo so it can move separately from the court."""
import cv2
import numpy as np
from .config import ROOT


def build(photo):
    """photo: {src, mask, add_polygons?}. Writes the mask once and reuses it."""
    dst = ROOT / photo["mask"]
    if dst.exists():
        return
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.enable_cpu_mem_arena = False
    s = ort.InferenceSession(str(ROOT / "assets/models/birefnet.onnx"), o)
    im = cv2.imread(str(ROOT / photo["src"]))
    x = cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype("float32")
    y = 1 / (1 + np.exp(-s.run(None, {s.get_inputs()[0].name: x})[-1].squeeze()))
    y = (y - y.min()) / (y.max() - y.min())
    cv2.imwrite(str(dst), cv2.resize((y * 255).astype("uint8"), im.shape[1::-1], interpolation=cv2.INTER_CUBIC))
