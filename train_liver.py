"""Train the liver network of the website again: U-Net, trained on cases 103-130, validated on 86 and 90.

python train_liver.py prepare --lits /path/to/LITS17
python train_liver.py train
"""
import argparse
import csv
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import lits

TRAIN, VALIDATION = list(range(103, 131)), [86, 90]
SIZE = 256
TUMOUR_WEIGHT = 4  # tumours are the part of the liver that the old network left out


def prepare_case(job):
    root, case, out = job
    cv2.setNumThreads(1)
    images, labels = [], []
    volume, seg = (np.asarray(image.dataobj) for image in lits.open_case(root, case))
    for z in range(volume.shape[2]):
        ct, label = (np.ascontiguousarray(lits.upright(a[:, :, z].T, case)) for a in (volume, seg))
        images.append(np.uint16(cv2.resize(lits.normalize(ct.astype(np.float64)), (SIZE, SIZE)) * 65535 + 0.5))
        blocks = label.reshape(SIZE, 2, SIZE, 2)
        liver = (blocks > 0).mean((1, 3)) >= 0.5
        labels.append(np.uint8(liver) + np.uint8(liver & (blocks == 2).any((1, 3))))
    np.savez(out / f"{case}.npz", images=np.stack(images), labels=np.stack(labels))
    return len(images)


def prepare(args):
    (args.out / "slices").mkdir(parents=True, exist_ok=True)
    jobs = [(args.lits, c, args.out / "slices") for c in TRAIN + VALIDATION]
    with ProcessPoolExecutor(args.workers) as pool:
        print(sum(pool.map(prepare_case, jobs)), "slices")


def load(folder, cases):
    data = [np.load(folder / f"{c}.npz") for c in cases]
    images, labels = (np.concatenate([d[k] for d in data]) for k in ("images", "labels"))
    return images, labels, np.repeat(cases, [len(d["labels"]) for d in data])


def augment(x, y):
    """Random rotation, scale and shift, and a random change of brightness and contrast.

    No flips: the liver and the spleen look alike, and only the side tells them apart."""
    import torch
    from torch.nn import functional as F
    n = len(x)
    r = lambda low, high: torch.rand(n, device=x.device) * (high - low) + low
    angle, scale = r(-20, 20) * math.pi / 180, r(0.8, 1.25)
    matrix = torch.stack([torch.stack([scale * angle.cos(), -scale * angle.sin(), r(-0.15, 0.15)], 1),
                          torch.stack([scale * angle.sin(), scale * angle.cos(), r(-0.15, 0.15)], 1)], 1)
    grid = F.affine_grid(matrix, (n, 1, SIZE, SIZE), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", align_corners=False)
    x = (x - 0.5) * r(0.8, 1.2)[:, None, None, None] + 0.5 + r(-0.08, 0.08)[:, None, None, None]
    return x.clamp(0, 1), y


def validate(net, images, labels, cases):
    """Dice of the whole scan and share of the tumour pixels that are kept, averaged over the cases."""
    import torch
    net.eval()
    found = []
    with torch.no_grad(), torch.autocast("cuda"):
        for i in range(0, len(images), 32):
            x = torch.from_numpy(images[i:i + 32].astype(np.float32) / 65535)[:, None].cuda()
            found.append((net(x) > 0.5).cpu().numpy())
    found, liver, tumour = np.concatenate(found), labels > 0, labels == 2
    result = [(2 * (found[s] & liver[s]).sum() / (found[s].sum() + liver[s].sum()),
               found[s][tumour[s]].mean()) for s in (cases == c for c in np.unique(cases))]
    return np.mean(result, 0)


def train(args):
    import torch
    from torch.nn import functional as F
    sys.path.insert(0, str(Path(__file__).parent / "website"))
    from engine import UNet
    torch.manual_seed(args.seed)
    random = np.random.default_rng(args.seed)
    torch.backends.cudnn.benchmark = True
    images, labels, _ = load(args.out / "slices", TRAIN[:args.cases])
    check = load(args.out / "slices", VALIDATION)
    has_liver = (labels > 0).any((1, 2))
    liver, empty = np.nonzero(has_liver)[0], np.nonzero(~has_liver)[0]
    count = len(liver) + min(len(liver) // 2, len(empty))
    print(f"{len(liver)} slices with liver, {len(empty)} without; {count} per epoch", flush=True)
    net = UNet().cuda()
    last = {}
    net.last.register_forward_hook(lambda module, inputs, output: last.update(logits=output))
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = args.epochs * (count // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.1)
    scaler, best = torch.amp.GradScaler("cuda"), 0
    with open(args.out / "log.csv", "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "loss", "scan_dice", "tumour_kept"])
        for epoch in range(1, args.epochs + 1):
            start, total = time.time(), 0.0
            net.train()
            order = random.permutation(np.concatenate([liver, random.choice(empty, count - len(liver), replace=False)]))
            for i in range(count // args.batch):
                pick = np.sort(order[i * args.batch:(i + 1) * args.batch])
                x = torch.from_numpy(images[pick].astype(np.float32) / 65535)[:, None].cuda()
                x, y = augment(x, torch.from_numpy(labels[pick]).float()[:, None].cuda())
                target, weight = (y > 0).float(), 1 + (TUMOUR_WEIGHT - 1) * (y > 1.5).float()
                with torch.autocast("cuda"):
                    net(x)
                z = last["logits"].float()
                p = z.sigmoid()
                dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
                loss = F.binary_cross_entropy_with_logits(z, target, weight) + dice
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                total += loss.item()
            scan_dice, kept = validate(net, *check)
            log.writerow([epoch, total / (count // args.batch), scan_dice, kept])
            file.flush()
            print(f"epoch {epoch}: loss {total / (count // args.batch):.4f}, validation dice {scan_dice:.4f}, "
                  f"tumour kept {kept:.4f}, {time.time() - start:.0f} s", flush=True)
            if scan_dice > best:
                best = scan_dice
                torch.save(net.state_dict(), args.out / "liver_unet_2to8_2026.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "train"])
    ap.add_argument("--lits")
    ap.add_argument("--out", type=Path, default=Path("results/liver"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cases", type=int, help="use only the first training cases, for a quick check")
    args = ap.parse_args()
    if args.step == "prepare" and not args.lits:
        ap.error("--lits is needed for this step")
    globals()[args.step](args)


if __name__ == "__main__":
    main()
