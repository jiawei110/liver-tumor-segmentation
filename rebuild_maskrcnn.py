"""Rebuild of the click-anchored Mask R-CNN, for the fusion in rebuild.py. Run "rebuild.py prepare" first.

python rebuild_maskrcnn.py train      train on cases 103-130
python rebuild_maskrcnn.py select     choose the merging rule on the validation cases 86 and 90
python rebuild_maskrcnn.py predict    one mask per lesion of the test cases
"""
import argparse
import json
import math
import random
import zipfile
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import RegionProposalNetwork, RPNHead, concat_box_prediction_layers

import lits
from rebuild import TEST, TRAIN, VAL

STRIDES = (4, 8, 16, 32, 64)
ANCHOR_SIZES = ((4, 8, 12), (16, 24, 32), (48, 64, 80), (96, 128, 160), (192, 224, 256))
ANCHORS_PER_CELL = 9
DEFAULT_RULE = {"nms": 0.7, "distance": False, "fraction": 0.25}


class ClickRPN(RegionProposalNetwork):
    """Region proposals only from the 3 x 3 grid cells around the clicked point of each image."""

    def nearby(self, click, shapes):
        chosen, start = [], 0
        for (h, w), stride in zip(shapes, STRIDES):
            col, row = (min(max(int(v) // stride, 1), n - 2) for v, n in zip(click, (w, h)))
            for r, c in product((row - 1, row, row + 1), (col - 1, col, col + 1)):
                first = start + (r * w + c) * ANCHORS_PER_CELL
                chosen.extend(range(first, first + ANCHORS_PER_CELL))
            start += h * w * ANCHORS_PER_CELL
        return chosen

    def forward(self, images, features, targets=None):
        features = list(features.values())
        objectness, deltas = self.head(features)
        shapes = [f.shape[-2:] for f in features]
        anchors = self.anchor_generator(images, features)
        objectness, deltas = concat_box_prediction_layers(objectness, deltas)
        n = len(anchors)
        keep = torch.tensor([self.nearby(c, shapes) for c in self.clicks], device=deltas.device)
        rows = torch.arange(n, device=deltas.device)[:, None]
        objectness = objectness.reshape(n, -1)[rows, keep]
        deltas = deltas.reshape(n, -1, 4)[rows, keep]
        anchors = [a[k] for a, k in zip(anchors, keep)]
        flat = deltas.reshape(-1, 4)
        proposals = self.box_coder.decode(flat.detach(), anchors).view(n, -1, 4)
        per_level = [9 * ANCHORS_PER_CELL] * len(STRIDES)
        boxes, _ = self.filter_proposals(proposals, objectness.reshape(-1, 1), images.image_sizes, per_level)
        if not self.training:
            return boxes, {}
        labels, matched = self.assign_targets_to_anchors(anchors, targets)
        regression = self.box_coder.encode(matched, anchors)
        cls, box = self.compute_loss(objectness.reshape(-1, 1), flat, labels, regression)
        return boxes, {"loss_objectness": cls, "loss_rpn_box_reg": box}


def build(pretrained):
    model = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None, weights_backbone=None,
        min_size=512, max_size=512, box_score_thresh=0.01, box_nms_thresh=DEFAULT_RULE["nms"],
        box_batch_size_per_image=128)
    model.rpn = ClickRPN(
        AnchorGenerator(ANCHOR_SIZES, ((0.5, 1.0, 2.0),) * 5), RPNHead(256, ANCHORS_PER_CELL),
        fg_iou_thresh=0.7, bg_iou_thresh=0.3, batch_size_per_image=256, positive_fraction=0.5,
        pre_nms_top_n={"training": 405, "testing": 405}, post_nms_top_n={"training": 405, "testing": 405},
        nms_thresh=0.7)
    model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


class Lesions(Dataset):
    """One item per lesion, with the click in the orientation of the prepared images."""

    def __init__(self, folder, split, cases=None):
        self.folder, self.split = folder, split
        self.items = [(case, z, nodule, 511 - x if 68 <= case <= 82 else x,
                       y if case <= 52 or 68 <= case <= 82 else 511 - y)
                      for case in cases or {"train": TRAIN, "val": VAL, "test": TEST}[split]
                      for z, nodule, x, y in lits.load_lesions("8to2" if split == "train" else "2to8")[case]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        case, z, _, x, y = self.items[i]
        name = f"{case}_{z + 1}.png"
        image = cv2.imread(str(self.folder / "images" / self.split / name), cv2.IMREAD_GRAYSCALE)
        mask = lits.component_at(cv2.imread(str(self.folder / "masks" / self.split / name), cv2.IMREAD_GRAYSCALE), x, y)
        return image, mask, (x, y), i


def as_input(images):
    return [torch.from_numpy(i).cuda(non_blocking=True).float().div(255).expand(3, -1, -1) for i in images]


def as_target(mask):
    ys, xs = np.nonzero(mask)
    box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return {"boxes": torch.tensor([box], dtype=torch.float32).cuda(), "labels": torch.ones(1, dtype=torch.int64).cuda(),
            "masks": torch.from_numpy(mask[None].astype(np.uint8)).cuda()}


def loader(data, batch, shuffle=False):
    return DataLoader(data, batch, shuffle=shuffle, num_workers=6, collate_fn=lambda b: list(zip(*b)), drop_last=shuffle)


@torch.no_grad()
def detect(model, images, clicks):
    model.eval()
    model.rpn.clicks = clicks
    with torch.autocast("cuda"):
        return [(d["masks"][:, 0] > 0.5) for d in model(as_input(images))]


def merge(masks, image, click, rule):
    """Each detection votes for its pixels; keep the enough-voted region at the clicked point. None if no detection."""
    if not len(masks):
        return None
    votes = masks.sum(0).cpu().numpy().astype(np.float32)
    x, y = click
    if rule["distance"]:  # the report's p = m * d, with d falling from 1 at the click to 0 at the farthest voted pixel
        rows, cols = np.indices(votes.shape)
        away = np.hypot(rows - y, cols - x)
        votes *= 1 - away / max(away[votes > 0].max(initial=0), 1)
    region = votes > (math.ceil(len(masks) * rule["fraction"]) if len(masks) > 1 else 0)
    region[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = True  # as in the project's surviving script
    return lits.component_at(region, x, y) & (image > 0)


def evaluate(model, data, rules):
    """Mean dice, precision and recall per rule. All rules must share one nms value."""
    model.roi_heads.nms_thresh = rules[0]["nms"]
    totals = np.zeros((len(rules), 3))
    count = 0
    for images, truths, clicks, _ in loader(data, 8):
        for image, truth, click, masks in zip(images, truths, clicks, detect(model, images, clicks)):
            if truth.sum() < lits.MIN_LESION_PIXELS:
                continue
            count += 1
            for i, rule in enumerate(rules):
                found = merge(masks, image, click, rule)
                totals[i] += lits.scores(truth, found) if found is not None else (0, 0, 0)
    return totals / count


def train(args, folder, cases=None):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data, val = Lesions(folder, "train", cases), Lesions(folder, "val")
    model = build(True).cuda()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=0.9,
                                weight_decay=1e-4)
    steps = len(data) // args.batch
    drops = [round(args.epochs * f) * steps for f in (0.67, 0.92)]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / 500) * 0.1 ** sum(i >= d for d in drops))
    scaler = torch.amp.GradScaler()
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        for images, masks, clicks, _ in loader(data, args.batch, shuffle=True):
            model.rpn.clicks = clicks
            with torch.autocast("cuda"):
                loss = sum(model(as_input(images), [as_target(m) for m in masks]).values())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
        dice, precision, recall = evaluate(model, val, [DEFAULT_RULE])[0]
        print(f"epoch {epoch}: loss {total / steps:.4f}, val dice {dice:.4f} {precision:.4f} {recall:.4f}", flush=True)
        if dice > best:
            best = dice
            torch.save(model.state_dict(), args.out / f"maskrcnn_seed{args.seed}.pt")


def load(args):
    model = build(False)
    model.load_state_dict(torch.load(args.out / f"maskrcnn_seed{args.seed}.pt", weights_only=True))
    return model.cuda()


def select(args, folder):
    model, results = load(args), []
    for nms in (0.7, 0.99):
        rules = [{"nms": nms, "distance": d, "fraction": f} for d in (False, True) for f in (0.1, 0.25, 0.5, 0.75)]
        for rule, values in zip(rules, evaluate(model, Lesions(folder, "val"), rules)):
            results.append((values[0], rule))
            print(rule, values.round(4), flush=True)
    best = max(results, key=lambda r: r[0])[1]
    (args.out / "maskrcnn_rule.json").write_text(json.dumps(best))
    print("chosen", best)


def predict(args, folder):
    model, data = load(args), Lesions(folder, "test")
    rule = json.loads((args.out / "maskrcnn_rule.json").read_text())
    model.roi_heads.nms_thresh = rule["nms"]
    with zipfile.ZipFile(args.out / f"maskrcnn_seed{args.seed}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for images, _, clicks, index in loader(data, 8):
            for image, click, i, masks in zip(images, clicks, index, detect(model, images, clicks)):
                found = merge(masks, image, click, rule)
                if found is not None:
                    case, z, nodule = data.items[i][:3]
                    options = [cv2.IMWRITE_PNG_BILEVEL, 1, cv2.IMWRITE_PNG_COMPRESSION, 9]
                    png = cv2.imencode(".png", found[::-1].astype(np.uint8) * 255, options)[1]
                    archive.writestr(f"{case}_{z}_{nodule}.png", png.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "select", "predict"])
    ap.add_argument("--out", type=Path, default=Path("results/rebuild"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    globals()[args.step](args, args.out / "yolo")


if __name__ == "__main__":
    main()
