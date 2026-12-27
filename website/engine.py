"""The networks behind the website: liver, one-click outline and automatic detection.

It runs the same code as the experiments. The only difference is that the liver comes from a network, not from labels.
"""
import json
import sys
import threading
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from scipy.ndimage import binary_fill_holes, gaussian_filter
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lits
import rebuild_maskrcnn as mrcnn
from crossval import YOLO_CONFIDENCE, maskrcnn_maps, yolo_map
from fusion import BOOSTING, RULE, at_click, click_features
from rebuild import CONFIDENCE, yolo_image

FILES = {"liver": "liver_unet_2to8_rebuild2026.pt", "yolo_click": "yolov8m_seg_2to8_rebuild2026.pt",
         "maskrcnn": "maskrcnn_2to8_rebuild2026.pt", "yolo_auto": "yolov8m_seg_8to2_rebuild2026.pt"}
SMALLEST_LIVER_PART = 200  # pixels
CLOSING = 15  # pixels; the liver network often leaves tumours out. Chosen on the validation cases 86 and 90
NEAR_LIVER = 30  # pixels; a click farther away is refused


def conv_block(a, b):
    layers = []
    for i in range(2):
        layers += [nn.Conv2d(a if i == 0 else b, b, 3, padding=1), nn.BatchNorm2d(b, eps=1e-3), nn.LeakyReLU(0.2)]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """models.unet in PyTorch."""

    def __init__(self):
        super().__init__()
        sizes = (1, 64, 128, 256, 512, 1024)
        self.down = nn.ModuleList(conv_block(a, b) for a, b in zip(sizes, sizes[1:]))
        self.up = nn.ModuleList(nn.ConvTranspose2d(2 * f, f, 2, 2) for f in (512, 256, 128, 64))
        self.join = nn.ModuleList(conv_block(2 * f, f) for f in (512, 256, 128, 64))
        self.last = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for up, join, skip in zip(self.up, self.join, skips[-2::-1]):
            x = join(torch.cat([up(x), skip], 1))
        return self.last(x).sigmoid()[:, 0]


def eight_bit(values):
    """The experiments stored the maps as 8-bit images."""
    return np.uint8(np.clip(values, 0, 1) * 255 + 0.5).astype(np.float32) / 255


class Engine:
    """All images are 512 x 512, in HU, with the spine at the bottom and the liver on the left."""

    def __init__(self, folder):
        from ultralytics import YOLO
        folder = Path(folder)
        missing = [name for name in FILES.values() if not (folder / name).exists()]
        if missing:
            raise FileNotFoundError(f"{folder} does not contain {', '.join(missing)}")
        if not torch.cuda.is_available():
            raise RuntimeError("an NVIDIA GPU is needed")
        self.lock = threading.Lock()  # one request at a time on the GPU
        self.liver_net = UNet()
        self.liver_net.load_state_dict(torch.load(folder / FILES["liver"], weights_only=True))
        self.liver_net.cuda().eval()
        self.yolo_click, self.yolo_auto = YOLO(folder / FILES["yolo_click"]), YOLO(folder / FILES["yolo_auto"])
        self.maskrcnn = mrcnn.build(False)
        self.maskrcnn.load_state_dict(torch.load(folder / FILES["maskrcnn"], weights_only=True))
        self.maskrcnn.roi_heads.nms_thresh = RULE["nms"]
        self.maskrcnn.cuda().eval()
        self.regression = json.loads((ROOT / "data" / "rebuild" / "regression.json").read_text())
        saved = joblib.load(BOOSTING)
        self.classifier, self.threshold = saved["classifier"], saved["threshold"]

    @torch.no_grad()
    def liver(self, ct):
        image = np.float32(cv2.resize(lits.normalize(ct.astype(np.float64)), (256, 256)))
        with self.lock:
            probability = self.liver_net(torch.from_numpy(image)[None, None].cuda())[0].cpu().numpy()
        mask = cv2.resize(probability, (512, 512)) > 0.5
        count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
        large = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= SMALLEST_LIVER_PART]
        liver = np.pad(np.isin(parts, large).astype(np.uint8), CLOSING)
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLOSING + 1,) * 2)
        inside = slice(CLOSING, -CLOSING)
        return binary_fill_holes(cv2.morphologyEx(liver, cv2.MORPH_CLOSE, disc)[inside, inside])

    @staticmethod
    def with_click(liver, x, y):
        """The liver with the surroundings of the click if it is just outside; None if it is far away."""
        if liver[y, x]:
            return liver
        near, around = np.zeros((2, 512, 512), np.uint8)
        cv2.circle(near, (x, y), NEAR_LIVER, 1, -1)
        cv2.circle(around, (x, y), CLOSING, 1, -1)
        return liver | (around > 0) if (liver & (near > 0)).any() else None

    def _yolo(self, model, ct, liver, confidence):
        image = cv2.cvtColor(np.ascontiguousarray(yolo_image(ct, liver)), cv2.COLOR_GRAY2BGR)
        with self.lock:
            return model.predict(image, conf=confidence, imgsz=512, verbose=False)[0]

    @torch.no_grad()
    def outline(self, ct, liver, x, y):
        """Masks of the fusion and of each method for a click at column x and row y."""
        ct, labels = ct.astype(np.float64), liver.astype(np.float64)
        yolo = np.ascontiguousarray(eight_bit(yolo_map(self._yolo(self.yolo_click, ct, labels, YOLO_CONFIDENCE)))[::-1])
        with self.lock, torch.autocast("cuda"):
            self.maskrcnn.rpn.clicks = [(x, 511 - y)]
            found = self.maskrcnn(mrcnn.as_input([np.ascontiguousarray(yolo_image(ct, labels))]))[0]
        count = len(found["scores"])
        maps = [np.ascontiguousarray(eight_bit(m)[::-1]) for m in maskrcnn_maps(found)] if count else [
            np.zeros((512, 512), np.float32)] * 3
        rows, cols, values, lesion, masks = click_features(
            ct, labels, x, y, maps, count, yolo, self.regression, gaussian_filter(np.clip(ct, -200, 400), 2),
            gaussian_filter(yolo, 2))
        allowed, region = np.zeros((2, 512, 512), bool)
        if len(rows):
            table = np.concatenate([values.astype(np.float32), np.tile(np.float32(lesion), (len(rows), 1))], 1)
            allowed[rows, cols] = True
            region[rows, cols] = self.classifier.predict_proba(table)[:, 1] > self.threshold
        return dict(zip(("fusion", "maskrcnn", "adaptive", "yolo"), (at_click(region, x, y, allowed), *masks)))

    def detect(self, ct, liver):
        """All tumours of one slice, without a click."""
        if not liver.any():
            return np.zeros((512, 512), bool)
        result = self._yolo(self.yolo_auto, ct, liver, CONFIDENCE)
        mask = np.zeros((512, 512), np.uint8)
        for outline in result.masks.xy if result.masks is not None else []:
            if len(outline):
                cv2.drawContours(mask, [outline.astype(np.int32)], -1, 255, -1)
        return (mask[::-1] > 0) & liver
