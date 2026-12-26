"""Standard Mask R-CNN, to compare with the click-anchored one in rebuild_maskrcnn.py. Run "rebuild.py prepare" first.

It searches the whole slice and learns all of its lesions at once. The click is only used afterwards:
  region   the predicted region at the click, as YOLOv8 and the U-Nets are scored
  merge    the detections that touch the click, merged like those of the click-anchored network

python maskrcnn_standard.py train      about as many steps as the click-anchored network
python maskrcnn_standard.py select     choose the settings of both on the validation cases 86 and 90
python maskrcnn_standard.py predict    one mask per lesion of the test cases, in <out>/region and <out>/merge
python rebuild.py score --lits LITS17 --out results/standard/region    (its "maskrcnn" row; also for merge)
"""
import argparse
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import RPNHead

import lits
from rebuild_maskrcnn import ANCHOR_SIZES, ANCHORS_PER_CELL, Lesions, as_input, loader, merge

EPOCH_RULE = {"kind": "region", "nms": 0.5, "score": 0.5}
RULES = [{"kind": "region", "nms": n, "score": round(s, 2)} for n in (0.5, 0.7) for s in np.arange(0.05, 0.96, 0.1)] + [
    {"kind": "merge", "nms": n, "distance": d, "fraction": f} for n in (0.7, 0.99) for d in (False, True)
    for f in (0.1, 0.25, 0.5, 0.75)]


def build(pretrained):
    model = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None, weights_backbone=None,
        min_size=512, max_size=512, box_score_thresh=0.01, box_detections_per_img=300)
    model.rpn.anchor_generator = AnchorGenerator(ANCHOR_SIZES, ((0.5, 1.0, 2.0),) * 5)
    model.rpn.head = RPNHead(256, ANCHORS_PER_CELL)
    model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


class Slices(Dataset):
    """One item per slice, with the clicks of all its lesions."""

    def __init__(self, folder, split):
        self.folder, self.split = folder, split
        self.lesions = {}
        for case, z, nodule, x, y in Lesions(folder, split).items:
            self.lesions.setdefault((case, z), []).append((nodule, x, y))
        if split == "train":  # every slice with a tumour
            self.names = sorted(p.stem for p in (folder / "images" / split).glob("*.png"))
        else:
            self.names = [f"{case}_{z + 1}" for case, z in self.lesions]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        case, number = map(int, self.names[i].split("_"))
        image, mask = (cv2.imread(str(self.folder / kind / self.split / f"{self.names[i]}.png"), cv2.IMREAD_GRAYSCALE)
                       for kind in ("images", "masks"))
        return image, mask, self.lesions.get((case, number - 1), []), i


def as_target(mask):
    count, labels = cv2.connectedComponents(mask, connectivity=4)
    masks = np.stack([labels == k for k in range(1, count)])
    boxes = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] for ys, xs in map(np.nonzero, masks)]
    return {"boxes": torch.tensor(np.array(boxes), dtype=torch.float32).cuda(),
            "labels": torch.ones(count - 1, dtype=torch.int64).cuda(),
            "masks": torch.from_numpy(masks.astype(np.uint8)).cuda()}


@torch.no_grad()
def detect(model, images, nms):
    model.eval()
    model.roi_heads.nms_thresh = nms
    with torch.autocast("cuda"):
        return [(d["masks"][:, 0] > 0.5, d["scores"]) for d in model(as_input(images))]


def at_click(masks, scores, image, x, y, rule):
    """The predicted mask of one lesion, or None."""
    if rule["kind"] == "merge":
        touching = masks[:, max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].flatten(1).any(1)
        return merge(masks[touching], image, (x, y), rule)
    union = masks[scores >= rule["score"]].any(0).cpu().numpy()
    return lits.component_at(union & (image > 0), x, y)


def evaluate(model, data, rules):
    totals, count = np.zeros((len(rules), 3)), 0
    for nms in sorted({r["nms"] for r in rules}):
        count = 0
        for images, truths, lesions, _ in loader(data, 8):
            for image, truth, points, (masks, scores) in zip(images, truths, lesions, detect(model, images, nms)):
                for _, x, y in points:
                    lesion = lits.component_at(truth, x, y)
                    if lesion.sum() < lits.MIN_LESION_PIXELS:
                        continue
                    count += 1
                    for i, rule in enumerate(rules):
                        if rule["nms"] == nms:
                            found = at_click(masks, scores, image, x, y, rule)
                            totals[i] += lits.scores(lesion, found) if found is not None else (0, 0, 0)
    return totals / count


def train(args, folder):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    data, val = Slices(folder, "train"), Slices(folder, "val")
    model = build(True).cuda()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=0.9,
                                weight_decay=1e-4)
    steps = len(data) // args.batch
    drops = [round(args.epochs * f) * steps for f in (0.67, 0.92)]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / 500) * 0.1 ** sum(i >= d for d in drops))
    scaler = torch.amp.GradScaler()
    print(f"{len(data)} slices, {steps * args.epochs} steps", flush=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        for images, masks, _, _ in loader(data, args.batch, shuffle=True):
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
        if epoch % 3 and epoch != args.epochs:
            continue
        dice, precision, recall = evaluate(model, val, [EPOCH_RULE])[0]
        print(f"epoch {epoch}: loss {total / steps:.4f}, val dice {dice:.4f} {precision:.4f} {recall:.4f}", flush=True)
        if dice > best:
            best = dice
            torch.save(model.state_dict(), args.out / f"standard_seed{args.seed}.pt")


def load(args):
    model = build(False)
    model.load_state_dict(torch.load(args.out / f"standard_seed{args.seed}.pt", weights_only=True))
    return model.cuda()


def select(args, folder):
    values = evaluate(load(args), Slices(folder, "val"), RULES)
    chosen = {}
    for rule, v in zip(RULES, values):
        print(rule, v.round(4))
        if rule["kind"] not in chosen or v[0] > chosen[rule["kind"]][0]:
            chosen[rule["kind"]] = (v[0], rule)
    chosen = {kind: rule for kind, (_, rule) in chosen.items()}
    (args.out / "standard_rules.json").write_text(json.dumps(chosen))
    print("chosen", chosen)


def predict(args, folder):
    model, data = load(args), Slices(folder, "test")
    for kind, rule in json.loads((args.out / "standard_rules.json").read_text()).items():
        (args.out / kind).mkdir(exist_ok=True)
        with zipfile.ZipFile(args.out / kind / f"maskrcnn_seed{args.seed}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for images, _, lesions, index in loader(data, 8):
                for image, points, i, (masks, scores) in zip(images, lesions, index, detect(model, images, rule["nms"])):
                    case, number = map(int, data.names[i].split("_"))
                    for nodule, x, y in points:
                        found = at_click(masks, scores, image, x, y, rule)
                        if found is not None and found.any():
                            options = [cv2.IMWRITE_PNG_BILEVEL, 1, cv2.IMWRITE_PNG_COMPRESSION, 9]
                            png = cv2.imencode(".png", found[::-1].astype(np.uint8) * 255, options)[1]
                            archive.writestr(f"{case}_{number - 1}_{nodule}.png", png.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "select", "predict"])
    ap.add_argument("--data", type=Path, default=Path("results/rebuild/yolo"), help="images made by rebuild.py prepare")
    ap.add_argument("--out", type=Path, default=Path("results/standard"))
    ap.add_argument("--epochs", type=int, default=39)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    globals()[args.step](args, args.data)


if __name__ == "__main__":
    main()
