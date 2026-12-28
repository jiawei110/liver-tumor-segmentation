"""Scores of the website, which finds the liver itself, on test cases of the 20% training split.

python evaluate_website.py tumors --lits LITS17    new fusion with the click, inside the liver found by the network
python evaluate_website.py liver --lits LITS17     liver network alone, on every 5th slice

Install website/requirements.txt first. The published scores are in data/website.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

import lits
from rebuild import TEST, VAL

sys.path.insert(0, str(Path(__file__).parent / "website"))
LIVER_TEST = [c for c in range(103) if c not in VAL + [88]]


def turned_click(x, y, case):
    """The click after lits.upright."""
    if case <= 52:
        return x, 511 - y
    return (511 - x, 511 - y) if 68 <= case <= 82 else (x, y)


def tumors(engine, root, case):
    volume, seg = lits.open_case(root, case)
    current = None
    for z, nodule, x, y in sorted(lits.load_lesions("2to8")[case]):
        if z != current:
            current = z
            ct, labels = (np.ascontiguousarray(lits.upright(lits.read_slice(a, z), case)) for a in (volume, seg))
            found = engine.liver(ct)
        x, y = turned_click(x, y, case)
        truth = lits.component_at(labels == 2, x, y)
        if truth.sum() < lits.MIN_LESION_PIXELS:
            continue
        liver = engine.with_click(found, x, y)
        outline = np.zeros_like(truth) if liver is None else engine.outline(ct, liver, x, y)["fusion"]
        yield case, z, nodule, int(liver is None), *lits.scores(truth, outline)


def liver(engine, root, case):
    """Raw output of the network, without the gap filling of the website."""
    import torch
    volume, seg = lits.open_case(root, case)
    hit = found = total = tumor = kept = 0
    for z in range(case % 5, volume.shape[2], 5):  # the first slice differs between cases
        ct, labels = (np.ascontiguousarray(lits.upright(lits.read_slice(a, z), case)) for a in (volume, seg))
        image = np.float32(cv2.resize(lits.normalize(ct), (256, 256)))
        with torch.no_grad():
            probability = engine.liver_net(torch.from_numpy(image)[None, None].cuda())[0].cpu().numpy()
        mask, truth = cv2.resize(probability, (512, 512)) > 0.5, labels > 0
        hit, found, total = hit + (mask & truth).sum(), found + mask.sum(), total + truth.sum()
        tumor, kept = tumor + (labels == 2).sum(), kept + (mask & (labels == 2)).sum()
    yield case, 2 * hit / (found + total), hit / found, hit / total, kept / tumor if tumor else ""


COLUMNS = {"tumors": ["case", "slice", "nodule_no", "refused", "dice", "precision", "recall"],
           "liver": ["case", "dice", "precision", "recall", "tumor_kept"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(COLUMNS))
    ap.add_argument("--lits", required=True, help="folder with volume-N.nii and segmentation-N.nii")
    ap.add_argument("--weights", type=Path, default=Path(__file__).parent / "website" / "weights")
    ap.add_argument("--cases", type=int, nargs="*", help="only these test cases (for a quick check)")
    ap.add_argument("--out", type=Path, default=Path("results/website"))
    args = ap.parse_args()
    from engine import Engine
    engine, rows = Engine(args.weights), []
    for case in args.cases or (TEST if args.step == "tumors" else LIVER_TEST):
        rows += globals()[args.step](engine, args.lits, case)
        print(f"case {case} done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{args.step}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS[args.step])
        w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in rows)
    dice, precision, recall = np.array([[row[COLUMNS[args.step].index(k)] for k in ("dice", "precision", "recall")]
                                        for row in rows]).mean(0)
    print(f"{len(rows)} {'lesions' if args.step == 'tumors' else 'scans'}, dice {dice:.4f}, precision {precision:.4f}, "
          f"recall {recall:.4f}, F-measure {2 * precision * recall / (precision + recall):.4f}")
    if args.step == "tumors":
        print(f"clicks refused: {np.mean([row[3] for row in rows]):.4f}")
    else:
        print(f"tumor area kept: {np.mean([row[4] for row in rows if row[4] != '']):.4f}")


if __name__ == "__main__":
    main()
