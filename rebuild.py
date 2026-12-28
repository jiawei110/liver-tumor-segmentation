"""Rebuild of the semi-supervised part of the project from its report (the original files are lost).

Trains on cases 103-130, validates on 86 and 90, tests on the other 92 cases of 0-102.

python rebuild.py prepare --lits LITS17      images and labels for YOLOv8, regression for adaptive thresholding
python rebuild.py train                      YOLOv8
python rebuild.py predict                    YOLOv8 predictions for the test cases
(train Mask R-CNN with rebuild_maskrcnn.py)
python rebuild.py score --lits LITS17        adaptive thresholding, YOLOv8, Mask R-CNN and their fusion,
                                             and the outlines of the new pixel-wise fusion (made by fusion.py)

"score" also works alone: it then uses the regression and the predictions in data/rebuild.
"""
import argparse
import csv
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

import evaluate_click as click
import lits

VAL = [86, 90]
TRAIN = lits.cases("8to2")
TEST = [c for c in lits.cases("2to8") if c not in VAL]
CONFIDENCE = 0.05  # from a surviving script of the project
PIXEL_FUSION = Path(__file__).parent / "data" / "fusion" / "test_masks.zip"
LARGE = 1000  # pixels; above this the report prefers YOLOv8


def yolo_image(ct, labels):
    """Width 150, centre 30, liver only, upside down: the orientation of the project's images."""
    image = np.clip((ct + 45) / 150, 0, 1) * 255 * (labels > 0)
    return image[::-1].astype(np.uint8)


def yolo_label(labels):
    tumor = (labels[::-1] == 2).astype(np.uint8)
    count, parts = cv2.connectedComponents(tumor, connectivity=4)
    lines = []
    for i in range(1, count):
        part = (parts == i).astype(np.uint8)
        if part.sum() < lits.MIN_LESION_PIXELS:
            part = cv2.dilate(part, np.ones((2, 2), np.uint8))
        outline = max(cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)
        if len(outline) > 2:
            lines.append("0 " + " ".join(f"{v / 512:.6g}" for v in outline.reshape(-1)))
    return "\n".join(lines)


def prepare_case(case, root, out):
    """Write the tumour slices of one case; return one regression row per lesion of a training case."""
    cv2.setNumThreads(1)
    volume, seg = lits.open_case(root, case)
    split = "train" if case in TRAIN else "val" if case in VAL else "test"
    for kind in ("images", "labels", "masks"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    points = {}
    for z, _, x, y in lits.load_lesions("8to2" if split == "train" else "2to8")[case]:
        points.setdefault(z, []).append((x, y))
    rows = []
    for z in np.flatnonzero((np.asarray(seg.dataobj) == 2).any((0, 1))):
        ct, labels = lits.read_slice(volume, z), lits.read_slice(seg, z)
        name = f"{case}_{z + 1}"
        turned = lits.upright(labels, case)
        cv2.imwrite(str(out / "images" / split / f"{name}.png"), yolo_image(lits.upright(ct, case), turned))
        (out / "labels" / split / f"{name}.txt").write_text(yolo_label(turned))
        cv2.imwrite(str(out / "masks" / split / f"{name}.png"), (turned[::-1] == 2).astype(np.uint8) * 255)
        for x, y in points.get(int(z), []) if split == "train" else []:
            hu = ct[lits.component_at(labels == 2, x, y)]
            if len(hu) >= lits.MIN_LESION_PIXELS:
                rows.append([ct[y, x], ct[y + 1, x], ct[y - 1, x], ct[y, x - 1], ct[y, x + 1], hu.mean(), hu.std()])
    return rows


def fit(columns, target):
    solution = np.linalg.lstsq(np.column_stack([columns, np.ones(len(target))]), target, rcond=None)[0]
    return solution[:-1].tolist(), float(solution[-1])


def prepare(args):
    out = args.out / "yolo"
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(partial(prepare_case, root=args.lits, out=out), TRAIN + VAL + TEST))
    rows = np.array([r for part in parts for r in part])
    mean_coef, mean_bias = fit(rows[:, :5], rows[:, 5])
    std_coef, std_bias = fit(rows[:, [0, 5]], rows[:, 6])
    model = {"mean_coef": mean_coef, "mean_bias": mean_bias, "std_coef": std_coef, "std_bias": std_bias}
    (args.out / "regression.json").write_text(json.dumps(model, indent=1))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: tumor\n")
    print(f"{len(rows)} training lesions", json.dumps(model))
    print({s: len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test")}, "slices")


def swapped(args):
    """data.yaml of the opposite split: train on 0-102, test on 103-130. The images are the same."""
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "data.yaml"
    path.write_text(f"path: {args.images.resolve()}\ntrain: images/test\nval: images/val\nnames:\n  0: tumor\n")
    return path


def train(args):
    from ultralytics import YOLO
    if args.mode == "8to2":
        args.data = swapped(args)
    # Settings from a surviving training run of the project.
    YOLO(args.start).train(
        data=str(args.data or args.out / "yolo" / "data.yaml"), epochs=args.epochs, imgsz=512, batch=args.batch, seed=args.seed,
        pretrained=False, hsv_h=0, hsv_s=0, hsv_v=0, translate=0, scale=0, fliplr=0, mosaic=0, erasing=0,
        project=str((args.out / "runs").resolve()), name=f"seed{args.seed}", exist_ok=True)


def predict(args):
    from ultralytics import YOLO
    model = YOLO(args.out / "runs" / f"seed{args.seed}" / "weights" / "best.pt")
    folder = args.images / "images" / "train" if args.mode == "8to2" else args.out / "yolo" / "images" / "test"
    images = sorted(folder.glob("*.png"))
    with zipfile.ZipFile(args.out / f"yolo_seed{args.seed}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for i in range(0, len(images), 32):
            batch = images[i:i + 32]
            for path, result in zip(batch, model.predict(batch, conf=CONFIDENCE, imgsz=512, verbose=False)):
                outlines = result.masks.xyn if result.masks is not None else []
                text = "\n".join("0 " + " ".join(f"{v:.6g}" for v in o.reshape(-1)) for o in outlines if len(o))
                if text:
                    archive.writestr(f"{path.stem}.txt", text)


def fuse(adaptive, yolo, maskrcnn):
    """The report's rule: adaptive; if that is large, YOLOv8, then Mask R-CNN, then adaptive again."""
    if adaptive.sum() > LARGE:
        if yolo.any():
            return yolo, "yolo"
        if maskrcnn.any():
            return maskrcnn, "maskrcnn"
    return adaptive, "adaptive"


def maskrcnn_mask(archive, case, z, nodule):
    try:
        data = archive.read(f"{case}_{z}_{nodule}.png")
    except KeyError:  # nothing detected
        return np.zeros((512, 512), bool)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) > 0


def score_case(case, root, labels_zip, masks_zip, fusion_zip, model):
    cv2.setNumThreads(1)
    volume, seg = lits.open_case(root, case)
    archive, masks, pixel_fusion = (zipfile.ZipFile(f) for f in (labels_zip, masks_zip, fusion_zip))
    rows, current = [], None
    for z, nodule, x, y in sorted(lits.load_lesions("2to8")[case]):
        if z != current:
            current, ct, labels = z, lits.read_slice(volume, z), lits.read_slice(seg, z)
            outlines = lits.upright(click.yolo_mask(archive, case, z), case)
        truth = lits.component_at(labels == 2, x, y)
        if truth.sum() < lits.MIN_LESION_PIXELS:
            continue
        original = click.adaptive(ct, labels, x, y, True)
        adaptive = click.adaptive(ct, labels, x, y, True, model)
        yolo = lits.component_at(outlines, x, y)
        maskrcnn = lits.upright(maskrcnn_mask(masks, case, z, nodule), case)
        fused, source = fuse(adaptive, yolo, maskrcnn)
        new = maskrcnn_mask(pixel_fusion, case, z, nodule)
        rows.append([case, z, nodule, int(truth.sum()), int(adaptive.sum()), source]
                    + [v for m in (original, adaptive, yolo, maskrcnn, fused, new) for v in lits.scores(truth, m)])
    return rows


def built(args, name):
    """A file made by the earlier steps, or the published copy of it."""
    return args.out / name if (args.out / name).exists() else Path(__file__).parent / "data" / "rebuild" / name


def score(args):
    args.out.mkdir(parents=True, exist_ok=True)
    model = json.loads(built(args, "regression.json").read_text())
    job = partial(score_case, root=args.lits, labels_zip=built(args, f"yolo_seed{args.seed}.zip"),
                  masks_zip=built(args, f"maskrcnn_seed{args.seed}.zip"), fusion_zip=args.pixel_fusion or PIXEL_FUSION, model=model)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(job, args.cases or TEST) for r in part]
    methods = ["adaptive_original_coefficients", "adaptive", "yolo", "maskrcnn", "fusion", "pixel_fusion"]
    part = "_part" if args.cases else ""
    with open(args.out / f"scores_seed{args.seed}{part}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "slice", "nodule_no", "pixels", "adaptive_pixels", "source"]
                   + [f"{m}_{k}" for m in methods for k in ("dice", "precision", "recall")])
        w.writerows(rows)
    values = np.array([r[6:] for r in rows]).mean(0).reshape(-1, 3)
    print(f"{len(rows)} lesions; dice, precision, recall, F of the averages")
    for method, (d, p, r) in zip(methods, values):
        print(f"{method}: {d:.4f} {p:.4f} {r:.4f} {2 * p * r / (p + r):.4f}")
    print("pixel_fusion outlines:", args.pixel_fusion or "data/fusion/test_masks.zip (published)")
    sources = [r[5] for r in rows]
    print({s: sources.count(s) for s in sorted(set(sources))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "train", "predict", "score"])
    ap.add_argument("--lits", help="folder with volume-N.nii and segmentation-N.nii")
    ap.add_argument("--out", type=Path, default=Path("results/rebuild"))
    ap.add_argument("--start", default="yolov8m-seg.pt", help="weights that YOLOv8 training starts from")
    ap.add_argument("--data", type=Path, help="another data.yaml for YOLOv8")
    ap.add_argument("--mode", choices=["2to8", "8to2"], default="2to8",
                    help="8to2: YOLOv8 for the fully automatic setting (train and predict only)")
    ap.add_argument("--images", type=Path, default=Path("results/rebuild/yolo"), help="8to2: images made by prepare")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cases", type=int, nargs="*", choices=TEST, metavar="N", help="score only these test cases (for a quick check)")
    ap.add_argument("--pixel-fusion", type=Path, metavar="ZIP",
                    help="score: outlines of the new fusion made by fusion.py masks (default: the published ones)")
    args = ap.parse_args()
    if args.mode == "8to2" and args.step not in ("train", "predict"):
        ap.error("--mode 8to2 is for train and predict; score it with evaluate_click.py --labels")
    if args.step in ("prepare", "score") and not args.lits:
        ap.error("--lits is needed for this step")
    if args.pixel_fusion and not args.pixel_fusion.is_file():
        ap.error(f"--pixel-fusion: {args.pixel_fusion} not found")
    globals()[args.step](args)


if __name__ == "__main__":
    main()
