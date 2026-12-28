"""Out-of-fold predictions of YOLOv8 and Mask R-CNN on the training cases, to design a fusion without the test cases.

python crossval.py train --fold K     train both networks without the cases of fold K (0-4)
python crossval.py export --fold K    soft predictions for the cases of fold K
python crossval.py export             soft predictions of the final networks for the test cases
"""
import argparse
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import lits
import rebuild
from rebuild import TEST, TRAIN

FOLDS = 5
YOLO_CONFIDENCE = 0.01


def folds():
    """Cases per fold, with similar numbers of lesions. A case is never split."""
    lesions = lits.load_lesions("8to2")
    groups, sizes = [[] for _ in range(FOLDS)], [0] * FOLDS
    for case in sorted(TRAIN, key=lambda c: -len(lesions[c])):
        k = sizes.index(min(sizes))
        groups[k].append(case)
        sizes[k] += len(lesions[case])
    return [sorted(g) for g in groups]


def slices(folder, split, cases):
    return sorted(p for p in (folder / "images" / split).glob("*.png") if int(p.stem.split("_")[0]) in cases)


def train(args, folder, out):
    import rebuild_maskrcnn as mrcnn
    cases = [c for c in TRAIN if c not in folds()[args.fold]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(str(p.resolve()) for p in slices(folder, "train", cases)))
    data = out / "data.yaml"
    data.write_text(f"train: {(out / 'train.txt').resolve()}\nval: {(folder / 'images' / 'val').resolve()}\n"
                    "names:\n  0: tumor\n")
    if not (out / "maskrcnn_seed0.pt").exists():
        mrcnn.train(SimpleNamespace(out=out, epochs=args.maskrcnn_epochs, batch=8, lr=0.005, seed=0), folder, cases)
    rebuild.train(SimpleNamespace(mode="2to8", out=out, data=data, start=args.start, epochs=args.yolo_epochs, batch=20,
                                  seed=0))


def png(array):
    return cv2.imencode(".png", np.uint8(np.clip(array, 0, 1) * 255 + 0.5), [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tobytes()


def yolo_map(result):
    """Highest YOLOv8 confidence at every pixel."""
    confidence = np.zeros((512, 512), np.float32)
    for outline, score in zip(result.masks.xy if result.masks is not None else [], result.boxes.conf.cpu()):
        shape = np.zeros((512, 512), np.uint8)
        if len(outline):
            cv2.fillPoly(shape, [outline.astype(np.int32)], 1)
        confidence = np.maximum(confidence, shape * float(score))
    return confidence


def maskrcnn_maps(found):
    """Share of votes, mean mask and best scored mask of all detections at one click."""
    masks = found["masks"][:, 0].float()
    maps = (masks > 0.5).float().mean(0), masks.mean(0), (masks * found["scores"][:, None, None]).amax(0)
    return [m.cpu().numpy() for m in maps]


def export(args, folder, out):
    """In the orientation of the prepared images: per slice the YOLOv8 confidence, per lesion three Mask R-CNN maps and the number of detections."""
    import torch
    import rebuild_maskrcnn as mrcnn
    from ultralytics import YOLO
    split, cases = ("test", TEST) if args.fold is None else ("train", folds()[args.fold])
    yolo = YOLO(out / "runs" / "seed0" / "weights" / "best.pt")
    model = mrcnn.load(SimpleNamespace(out=out, seed=0))
    model.roi_heads.nms_thresh = 0.99
    model.eval()
    data = mrcnn.Lesions(folder, split, cases)
    with zipfile.ZipFile(args.out / f"soft_{'test' if args.fold is None else args.fold}.zip", "w") as archive:
        paths = slices(folder, split, cases)
        for i in range(0, len(paths), 32):
            batch = paths[i:i + 32]
            for path, result in zip(batch, yolo.predict(batch, conf=YOLO_CONFIDENCE, imgsz=512, verbose=False)):
                archive.writestr(f"yolo/{path.stem}.png", png(yolo_map(result)))
        with torch.no_grad():
            for images, _, clicks, index in mrcnn.loader(data, 8):
                model.rpn.clicks = clicks
                with torch.autocast("cuda"):
                    found = model(mrcnn.as_input(images))
                for i, d in zip(index, found):
                    if not len(d["scores"]):
                        continue
                    case, z, nodule = data.items[i][:3]
                    archive.writestr(f"count/{case}_{z}_{nodule}.txt", str(len(d["scores"])))
                    for name, values in zip(("votes", "mean", "best"), maskrcnn_maps(d)):
                        archive.writestr(f"{name}/{case}_{z}_{nodule}.png", png(values))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "export", "folds"])
    ap.add_argument("--fold", type=int, choices=range(FOLDS))
    ap.add_argument("--rebuilt", type=Path, default=Path("results/rebuild"), help="output folder of rebuild.py")
    ap.add_argument("--out", type=Path, default=Path("results/crossval"))
    ap.add_argument("--start", default="yolov8m-seg.pt")
    ap.add_argument("--yolo-epochs", type=int, default=100)
    ap.add_argument("--maskrcnn-epochs", type=int, default=12)
    args = ap.parse_args()
    if args.step == "folds":
        print(folds())
        return
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.rebuilt if args.fold is None else args.out / f"fold{args.fold}"
    globals()[args.step](args, args.rebuilt / "yolo", out)


if __name__ == "__main__":
    main()
