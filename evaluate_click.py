"""Recompute the scores of adaptive thresholding and YOLOv8 on the 8to2 test cases (103-130).

python evaluate_click.py --lits /path/to/LITS17 --method adaptive
python evaluate_click.py --lits /path/to/LITS17 --method yolo

YOLOv8 is scored from the predictions saved by the project (data/yolo_8to2_labels.zip); its weights are lost.
"""
import argparse
import csv
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import lits

LABELS = Path(__file__).parent / "data" / "yolo_8to2_labels.zip"
KERNEL = np.ones((5, 5), np.uint8)
# Two linear regressions: tumour mean HU from the clicked point and its four neighbours, then tumour standard deviation.
ORIGINAL_MODEL = {
    "mean_coef": [-0.1468402052584294, 0.16512523754107133, 0.188940488600053, 0.16915167476068355, 0.1648528557869995],
    "mean_bias": 33.27249828926454,
    "std_coef": [-0.03004109919214757, 0.044862257634500934],
    "std_bias": 27.748309325717095,
}


def adaptive(ct, labels, x, y, fixed, model=ORIGINAL_MODEL):
    """Region grown from (x, y) over pixels at or below mean + 0.5 * std."""
    clicked = ct[y, x]
    neighbours = np.array([ct[y + 1, x], ct[y - 1, x], ct[y, x - 1], ct[y, x + 1]])
    if not fixed:  # the original table stored them as int8, so 130 HU became -126
        neighbours = (neighbours + 128) % 256 - 128
    mean = np.dot(model["mean_coef"], [clicked, *neighbours]) + model["mean_bias"]
    threshold = mean + 0.5 * (np.dot(model["std_coef"], [clicked, mean]) + model["std_bias"])
    liver = np.where(labels > 0, ct, 1000.0)
    liver[y, x] = -1000
    for _ in range(150):
        region = lits.component_at(liver <= threshold, x, y)
        if region.sum() > 20:
            break
        threshold += 0.1
    region = (region & (labels > 0) & (ct > -45)).astype(np.uint8)
    return cv2.erode(cv2.dilate(region, KERNEL), KERNEL) > 0


def yolo_mask(archive, case, z):
    """All predicted polygons of one slice. The images were upside down and numbered from 1."""
    mask = np.zeros((512, 512), np.uint8)
    try:
        lines = archive.read(f"{case}_{z + 1}.txt").decode().splitlines()
    except KeyError:
        return mask > 0
    for line in lines:
        points = (np.array(line.split()[1:], dtype=float) * 512).astype(np.int32).reshape(-1, 1, 2)
        if len(points):  # one saved line has no coordinates
            cv2.drawContours(mask, [points], -1, 255, -1)
    return mask[::-1] > 0


def run_case(args):
    root, case, lesions, method, fixed, labels_zip = args
    cv2.setNumThreads(1)
    volume, seg = lits.open_case(root, case)
    archive = zipfile.ZipFile(labels_zip) if method == "yolo" else None
    rows, current = [], None
    for z, nodule, x, y in sorted(lesions):
        if z != current:
            current, labels = z, lits.read_slice(seg, z)
            source = lits.read_slice(volume, z) if method == "adaptive" else yolo_mask(archive, case, z)
        truth = lits.component_at(labels == 2, x, y)
        if truth.sum() < lits.MIN_LESION_PIXELS:
            continue
        if method == "adaptive":
            pred = adaptive(source, labels, x, y, fixed)
        else:  # the original script looked one row away from the clicked point
            pred = lits.component_at(source, x, max(y - 1, 0))
        rows.append((case, z, nodule, *lits.scores(truth, pred)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lits", required=True, help="folder with volume-N.nii and segmentation-N.nii")
    ap.add_argument("--method", required=True, choices=["adaptive", "yolo"])
    ap.add_argument("--fixed", action="store_true", help="adaptive only: use the true HU values (see docs/details.md)")
    ap.add_argument("--labels", default=LABELS, help="yolo only: another file of predictions, made by rebuild.py predict")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    lesions = lits.load_lesions("8to2", "lesions_adaptive_test.csv" if args.method == "adaptive" else None)
    jobs = [(args.lits, c, lesions[c], args.method, args.fixed, args.labels) for c in lits.cases("8to2")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for part in pool.map(run_case, jobs) for row in part]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.method + ("_fixed" if args.fixed else "")
    with open(out / f"{name}_8to2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "slice", "nodule_no", "dice", "precision", "recall"])
        w.writerows(rows)
    dice, precision, recall = np.array([r[3:] for r in rows]).mean(0)
    print(f"{name}: {len(rows)} lesions, dice {dice:.4f}, precision {precision:.4f}, recall {recall:.4f}, "
          f"F-measure {2 * precision * recall / (precision + recall):.4f}")


if __name__ == "__main__":
    main()
