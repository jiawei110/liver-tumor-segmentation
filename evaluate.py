"""Recompute the project's dice / precision / recall from LiTS17 and trained weights.

python evaluate.py --lits /path/to/LITS17 --weights /path/to/models --run unet_8to2_e100
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import lits

HERE = Path(__file__).parent


def predict(model, images, batch):
    images = np.stack(images)
    return model.predict(images if images.ndim == 4 else images[..., None], batch_size=batch, verbose=0)[..., 0]


def tumor_case(model, root, case, lesions, thresholds, aligned, upright, jpg, batch):
    volume, labels = lits.open_case(root, case)
    depth = volume.shape[2]
    shift = 0 if aligned or jpg else 1
    truth_slices = sorted({z for z, *_ in lesions})
    inputs = {}
    for z in truth_slices:
        s = min(z + shift, depth - 1)
        ct, seg = lits.read_slice(volume, s), lits.read_slice(labels, s)
        inputs[z] = lits.jpg_crop(ct, seg, case, upright or not aligned) if jpg else lits.liver_crop(ct, seg)
        if upright and not jpg:
            inputs[z] = lits.upright(inputs[z], case)
    probs = dict(zip(truth_slices, predict(model, [inputs[z] for z in truth_slices], batch)))
    if upright:
        probs = {z: lits.upright(p, case) for z, p in probs.items()}
    masks = {(z, t): lits.enlarge(probs[z] > t) for z in truth_slices for t in thresholds}
    tumors = {z: lits.read_slice(labels, z) == 2 for z in truth_slices}
    for z, nodule, x, y in lesions:
        truth = lits.component_at(tumors[z], x, y)
        if truth.sum() < lits.MIN_LESION_PIXELS:
            continue
        for t in thresholds:
            yield t, (case, z, nodule, *lits.scores(truth, lits.component_at(masks[z, t], x, y)))


def liver_case(model, root, case, thresholds, preprocess, upright, batch):
    import cv2
    volume, labels = lits.open_case(root, case)
    for start in range(0, volume.shape[2], 64):
        zs = range(start, min(start + 64, volume.shape[2]))
        truths = [lits.read_slice(labels, z) > 0 for z in zs]
        keep = [i for i, m in enumerate(truths) if m.any() and not m.all()]
        if not keep:
            continue
        images = [np.float32(cv2.resize(preprocess(lits.read_slice(volume, zs[i])).astype(np.float64), (256, 256)))
                  for i in keep]
        if upright:
            images = [lits.upright(image, case) for image in images]
        for i, prob in zip(keep, predict(model, images, batch)):
            if upright:
                prob = lits.upright(prob, case)
            for t in thresholds:
                yield t, (case, zs[i], 0, *lits.scores(truths[i], lits.enlarge(prob > t)))


def main():
    runs = json.loads((HERE / "data" / "runs.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lits", required=True, help="folder with volume-N.nii and segmentation-N.nii")
    ap.add_argument("--weights", required=True, help="folder with RUN.h5 files, or the one the paths in data/runs.json start from")
    ap.add_argument("--run", required=True, choices=sorted(runs))
    ap.add_argument("--aligned", action="store_true",
                    help="use the ground-truth slice and orientation as network input (see docs/details.md)")
    ap.add_argument("--upright", action="store_true",
                    help="turn the scans of cases 0-52 and 68-82 like the others before prediction (see docs/details.md)")
    ap.add_argument("--cases", type=int, nargs="*", help="only these cases (for a quick check)")
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="leave out these cases")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="results", help="folder for the per-lesion csv files")
    args = ap.parse_args()

    from models import BUILDERS
    run = runs[args.run]
    model = BUILDERS[run["model"]]()
    weights = Path(args.weights) / f"{args.run}.h5"  # name in the GitHub release
    if not weights.exists():
        weights = Path(args.weights) / run["weights"]
    model.load_weights(str(weights))
    thresholds = [r["threshold"] for r in run["reported"]]
    selected = [c for c in lits.cases(run["mode"])
                if c <= run.get("last_case", 130) and c not in run.get("skip_cases", [])
                and (not args.cases or c in args.cases) and c not in args.skip]
    lesions = lits.load_lesions(run["mode"])
    rows = {t: [] for t in thresholds}
    for case in selected:
        if run["target"] == "tumor":
            found = tumor_case(model, args.lits, case, lesions[case], thresholds, args.aligned, args.upright,
                               run["model"] == "seresnet152_unet", args.batch)
        else:
            found = liver_case(model, args.lits, case, thresholds,
                               lits.window_30_150 if run.get("window") else lits.normalize, args.upright, args.batch)
        for t, row in found:
            rows[t].append(row)
        print(f"case {case} done", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_aligned" * args.aligned + "_upright" * args.upright
    print(f"\n{args.run}{tag}: threshold | rows | dice precision recall | F-measure | reported dice precision recall")
    for r in run["reported"]:
        t = r["threshold"]
        with open(out / f"{args.run}{tag}_p{t}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "slice", "nodule_no", "dice", "precision", "recall"])
            w.writerows(rows[t])
        mean = np.array([row[3:] for row in rows[t]]).mean(0)
        print(f"{t} | {len(rows[t])} | " + " ".join(f"{v:.4f}" for v in mean)
              + f" | {2 * mean[1] * mean[2] / (mean[1] + mean[2]):.4f} | "
              + " ".join(f"{r[k]:.4f}" for k in ("dice", "precision", "recall")))


if __name__ == "__main__":
    main()
