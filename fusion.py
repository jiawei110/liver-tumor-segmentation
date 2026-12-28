"""Pixel-wise fusion of adaptive thresholding, YOLOv8 and Mask R-CNN, designed without the test cases.

python fusion.py features --lits LITS17    pixel features from the out-of-fold predictions of crossval.py
python fusion.py develop                   compare fusions on the training cases by cross-validation
python fusion.py features --lits LITS17 --test
python fusion.py test --method NAME        train the chosen fusion on all training cases and score the test cases
python fusion.py export                    save the final gradient boosting classifier for the website
python fusion.py masks                     its outlines of the test lesions, for rebuild.py score
"""
import argparse
import itertools
import json
import math
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

import evaluate_click as click
import lits
from crossval import FOLDS, folds
from rebuild import TEST, TRAIN, fit

RULE = json.loads((Path(__file__).parent / "data" / "rebuild" / "maskrcnn_rule.json").read_text())
BOOSTING = Path(__file__).parent / "data" / "fusion" / "boosting.joblib"
PIXEL = ["votes", "mean", "best", "yolo", "yolo_here", "adaptive", "margin", "margin_smooth", "hu", "hu_smooth",
         "distance", "votes_smooth", "yolo_smooth", "adaptive_smooth"]
LESION = ["log_maskrcnn", "log_yolo", "log_adaptive", "maskrcnn_yolo", "maskrcnn_adaptive", "yolo_adaptive",
          "count", "best_score", "yolo_score", "mean_hu", "std_hu"]
METHODS = ["maskrcnn", "adaptive", "yolo"]
METRICS = ("dice", "precision", "recall")
SEED = 0


def regression_rows(case, root):
    volume, seg = lits.open_case(root, case)
    rows, current = [], None
    for z, _, x, y in sorted(lits.load_lesions("8to2")[case]):
        if z != current:
            current, ct, labels = z, lits.read_slice(volume, z), lits.read_slice(seg, z)
        hu = ct[lits.component_at(labels == 2, x, y)]
        if len(hu) >= lits.MIN_LESION_PIXELS:
            rows.append([ct[y, x], ct[y + 1, x], ct[y - 1, x], ct[y, x - 1], ct[y, x + 1], hu.mean(), hu.std()])
    return np.array(rows)


def regression(rows):
    mean_coef, mean_bias = fit(rows[:, :5], rows[:, 5])
    std_coef, std_bias = fit(rows[:, [0, 5]], rows[:, 6])
    return {"mean_coef": mean_coef, "mean_bias": mean_bias, "std_coef": std_coef, "std_bias": std_bias}


def at_click(region, x, y, allowed):
    """The region at the clicked point, with the 5 x 5 square of rebuild_maskrcnn.merge."""
    region = region.copy()
    region[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = True
    return lits.component_at(region, x, y) & allowed


def maskrcnn_mask(votes, count, x, y, allowed):
    """rebuild_maskrcnn.merge, from the stored share of votes."""
    if not count:
        return np.zeros_like(allowed)
    rows, cols = np.indices(votes.shape)
    away = np.hypot(rows - y, cols - x)
    support = np.round(votes * count).astype(np.float32)
    support *= 1 - away / max(away[support > 0].max(initial=0), 1)
    return at_click(support > (math.ceil(count * RULE["fraction"]) if count > 1 else 0), x, y, allowed)


def overlap(a, b):
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 0.0


def click_features(ct, labels, x, y, maps, count, yolo, model, smooth_hu, smooth_yolo):
    """The input of the fusion for one click: candidate pixels, their features, the lesion features and the mask of
    each method. labels is above 0 in the liver; maps and count come from crossval.maskrcnn_maps."""
    votes, mean, best = maps
    liver = labels > 0
    allowed = liver & (np.clip((ct + 45) / 150, 0, 1) * 255 >= 1)  # non-black in the prepared image
    maskrcnn = maskrcnn_mask(votes, count, x, y, allowed)
    adaptive = click.adaptive(ct, labels, x, y, True, model)
    yolo_here = lits.component_at(yolo >= 0.05, x, y)
    near = np.array([ct[y, x], ct[y + 1, x], ct[y - 1, x], ct[y, x - 1], ct[y, x + 1]])
    predicted_mean = float(np.dot(model["mean_coef"], near) + model["mean_bias"])
    predicted_std = max(float(np.dot(model["std_coef"], [near[0], predicted_mean]) + model["std_bias"]), 1)
    limit = predicted_mean + 0.5 * predicted_std
    region = (votes > 0) | adaptive | yolo_here | maskrcnn
    region[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = True
    region = (cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & allowed
    rows, cols = np.nonzero(region)
    scale = max(math.sqrt(maskrcnn.sum() if maskrcnn.any() else adaptive.sum()), 5)
    columns = [votes, mean, best, yolo, yolo_here, adaptive, np.clip((limit - ct) / predicted_std, -9, 9),
               np.clip((limit - smooth_hu) / predicted_std, -9, 9), np.clip(ct, -200, 400) / 100, smooth_hu / 100,
               np.minimum(np.hypot(*(np.indices(ct.shape) - np.array([y, x])[:, None, None])) / scale, 20),
               gaussian_filter(votes, 2), smooth_yolo, gaussian_filter(adaptive.astype(np.float32), 2)]
    values = np.stack([c[rows, cols] for c in columns], 1).astype(np.float16)
    masks = [maskrcnn, adaptive, yolo_here]
    lesion = [*(math.log1p(m.sum()) for m in (maskrcnn, yolo_here, adaptive)), overlap(maskrcnn, yolo_here),
              overlap(maskrcnn, adaptive), overlap(yolo_here, adaptive), count, best.max(),
              yolo[yolo_here].max(initial=0), predicted_mean, predicted_std]
    return rows, cols, values, lesion, masks


def case_features(job, root, out):
    case, soft, model = job
    cv2.setNumThreads(1)
    volume, seg = lits.open_case(root, case)
    archive = zipfile.ZipFile(soft)
    names = set(archive.namelist())

    def read(name):
        if name not in names:
            return np.zeros((512, 512), np.float32)
        image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        return np.ascontiguousarray(lits.upright(image[::-1], case)).astype(np.float32) / 255

    pixels, targets, places, starts, lesions, info = [], [], [], [0], [], []
    current = None
    for z, nodule, x, y in sorted(lits.load_lesions("8to2" if case in TRAIN else "2to8")[case]):
        if z != current:
            current, ct, labels = z, lits.read_slice(volume, z), lits.read_slice(seg, z)
            yolo = read(f"yolo/{case}_{z + 1}.png")
            smooth_hu, smooth_yolo = gaussian_filter(np.clip(ct, -200, 400), 2), gaussian_filter(yolo, 2)
        truth = lits.component_at(labels == 2, x, y)
        if truth.sum() < lits.MIN_LESION_PIXELS:
            continue
        name = f"{case}_{z}_{nodule}"
        votes, mean, best = (read(f"{k}/{name}.png") for k in ("votes", "mean", "best"))
        count = int(archive.read(f"count/{name}.txt")) if f"count/{name}.txt" in names else 0
        rows, cols, values, lesion, masks = click_features(ct, labels, x, y, (votes, mean, best), count, yolo, model,
                                                           smooth_hu, smooth_yolo)
        pixels.append(values)
        targets.append(np.stack([truth[rows, cols]] + [m[rows, cols] for m in masks], 1))
        places.append(np.stack([rows, cols], 1).astype(np.int16))
        starts.append(starts[-1] + len(rows))
        lesions.append(lesion)
        info.append([case, z, nodule, x, y, truth.sum(), *(v for m in masks for v in lits.scores(truth, m))])
    np.savez(out / f"{case}.npz", pixels=np.concatenate(pixels), targets=np.concatenate(targets),
             places=np.concatenate(places), starts=starts, lesions=np.array(lesions, np.float32), info=np.array(info))
    return case, len(info), starts[-1]


def features(args):
    out = args.out / ("features_test" if args.test else "features")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.test:
            model = json.loads((Path(__file__).parent / "data" / "rebuild" / "regression.json").read_text())
            jobs = [(c, args.out / "soft_test.zip", model) for c in TEST]
        else:
            rows = dict(zip(TRAIN, pool.map(partial(regression_rows, root=args.lits), TRAIN)))
            jobs = []
            for k, cases in enumerate(folds()):
                if args.folds and k not in args.folds:
                    continue
                model = regression(np.concatenate([rows[c] for c in TRAIN if c not in cases]))
                jobs += [(c, args.out / f"soft_{k}.zip", model) for c in cases]
        for case, lesions, count in pool.map(partial(case_features, root=args.lits, out=out), jobs):
            print(f"case {case}: {lesions} lesions, {count} pixels", flush=True)


class Data:
    def __init__(self, folder, cases):
        parts = [np.load(folder / f"{c}.npz") for c in cases]
        self.lesions = np.concatenate([p["lesions"] for p in parts])
        self.info = np.concatenate([p["info"] for p in parts])
        self.pixels = np.concatenate([p["pixels"] for p in parts])
        self.targets = np.concatenate([p["targets"] for p in parts])
        self.places = np.concatenate([p["places"] for p in parts])
        offsets = np.cumsum([0] + [p["starts"][-1] for p in parts])
        self.starts = np.concatenate([p["starts"][:-1] + o for p, o in zip(parts, offsets)] + [offsets[-1:]])
        self.owner = np.repeat(np.arange(len(self.info)), np.diff(self.starts))

    def score(self, method):
        i = 6 + 3 * METHODS.index(method)
        return self.info[:, i:i + 3]

    def table(self, rows=slice(None)):
        return np.concatenate([self.pixels[rows].astype(np.float32), self.lesions[self.owner[rows]]], 1)

    def outlines(self, probability, threshold):
        """Lesion number, first and last pixel, and which of these pixels are in the region at the click."""
        for i, (a, b) in enumerate(zip(self.starts[:-1], self.starts[1:])):
            rows, cols = self.places[a:b].T.astype(int)
            top, left = rows.min(), cols.min()
            allowed = np.zeros((rows.max() - top + 1, cols.max() - left + 1), bool)
            allowed[rows - top, cols - left] = True
            region = np.zeros_like(allowed)
            region[rows - top, cols - left] = probability[a:b] > threshold
            x, y = int(self.info[i, 3]) - left, int(self.info[i, 4]) - top
            if not (0 <= y < region.shape[0] and 0 <= x < region.shape[1]):
                continue
            yield i, a, b, at_click(region, x, y, allowed)[rows - top, cols - left]

    def masks_to_scores(self, probability, threshold):
        """Region at the click above the threshold, scored against the whole lesion."""
        result = np.zeros((len(self.info), 3))
        for i, a, b, chosen in self.outlines(probability, threshold):
            hit, size, total = (chosen & self.targets[a:b, 0]).sum(), chosen.sum(), self.info[i, 5]
            result[i] = 2 * hit / (size + total), hit / size if size else 0, hit / total
        return result


THRESHOLDS = np.arange(0.1, 0.95, 0.05)


class PixelModel:
    """A pixel classifier; every lesion has the same total weight, so that large ones do not dominate."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, data):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(SEED)
        sizes = np.diff(data.starts)
        take = rng.random(len(data.owner)) < np.minimum(1, 400 / sizes)[data.owner]  # about 400 pixels per lesion
        weight = 1 / np.bincount(data.owner[take], minlength=len(sizes))[data.owner[take]]
        weight /= weight.mean()
        x, y = data.table(take), data.targets[take, 0]
        if self.kind == "logistic":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
            self.model.fit(x, y, logisticregression__sample_weight=weight)
        else:
            self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                        min_samples_leaf=2000, l2_regularization=10, random_state=SEED)
            self.model.fit(x, y, sample_weight=weight)
        return self

    def predict(self, data):
        return np.concatenate([self.model.predict_proba(data.table(slice(i, i + 2_000_000)))[:, 1]
                               for i in range(0, len(data.owner), 2_000_000)])


class CNNModel:
    """A small U-Net on a 256 x 256 window around the click. Outside the window Mask R-CNN decides."""
    SIZE = 256

    def window(self, data, i):
        a, b = data.starts[i], data.starts[i + 1]
        place = data.places[a:b].astype(int) - data.info[i, [4, 3]].astype(int) + self.SIZE // 2
        inside = ((place >= 0) & (place < self.SIZE)).all(1)
        return a + np.flatnonzero(inside), place[inside]

    def batch(self, data, chosen):
        import torch
        n = len(PIXEL)
        x = np.zeros((len(chosen), n + 1, self.SIZE, self.SIZE), np.float32)
        y = np.zeros((len(chosen), self.SIZE, self.SIZE), np.float32)
        index = []
        for j, i in enumerate(chosen):
            rows, place = self.window(data, i)
            x[j, :n, place[:, 0], place[:, 1]] = data.pixels[rows]
            x[j, n, place[:, 0], place[:, 1]] = 1
            y[j, place[:, 0], place[:, 1]] = data.targets[rows, 0]
            index.append((rows, place))
        return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), index

    def fit(self, data, epochs=12):
        import torch
        from torch import nn

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

        class Net(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.down = nn.ModuleList([block(c, 16), block(16, 32), block(32, 64), block(64, 64)])
                self.up = nn.ModuleList([block(128, 32), block(64, 16), block(32, 16)])
                self.last = nn.Conv2d(16, 1, 1)

            def forward(self, x):
                skips = []
                for i, layer in enumerate(self.down):
                    x = layer(x if i == 0 else nn.functional.max_pool2d(x, 2))
                    skips.append(x)
                for layer, skip in zip(self.up, skips[-2::-1]):
                    x = layer(torch.cat([nn.functional.interpolate(x, scale_factor=2), skip], 1))
                return self.last(x)[:, 0]

        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        self.net = Net(len(PIXEL) + 1).cuda()
        steps = len(data.info) // 32
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps * epochs)
        for _ in range(epochs):
            order = rng.permutation(len(data.info))
            for s in range(steps):
                x, y, _ = self.batch(data, order[s * 32:s * 32 + 32])
                known = x[:, -1]
                logit = self.net(x)
                loss = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * known
                loss = (loss.sum((1, 2)) / known.sum((1, 2)).clamp(min=1)).mean()
                p = logit.sigmoid() * known
                loss = loss + (1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
        return self

    def predict(self, data):
        import torch
        result = data.targets[:, 1].astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            for s in range(0, len(data.info), 64):
                x, _, index = self.batch(data, range(s, min(s + 64, len(data.info))))
                p = self.net(x).sigmoid().cpu().numpy()
                for q, (rows, place) in zip(p, index):
                    result[rows] = q[place[:, 0], place[:, 1]]
        return result


class Selector:
    """Control: predict the dice of each method from the lesion features and take the best one, unchanged."""

    def fit(self, data):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.models = [HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                                     min_samples_leaf=100, l2_regularization=10, random_state=SEED)
                       .fit(data.lesions, data.score(m)[:, 0]) for m in METHODS]
        return self

    def scores(self, data):
        chosen = np.argmax([m.predict(data.lesions) for m in self.models], 0)
        return np.stack([data.score(m) for m in METHODS])[chosen, np.arange(len(chosen))]


def vote(data):
    """Pixels marked by at least two of the three methods."""
    return data.masks_to_scores((data.targets[:, 1:].sum(1) >= 2).astype(np.float32), 0.5)


def f_measure(scores):
    _, p, r = scores.mean(0)
    return 2 * p * r / (p + r)


def curve(data, probability):
    """Summed scores at every threshold, so that folds can be pooled."""
    return np.stack([data.masks_to_scores(probability, t).sum(0) for t in THRESHOLDS])


def best_threshold(curves):
    return float(THRESHOLDS[int(np.argmax([f_measure(row[None]) for row in np.sum(curves, 0)]))])


def make(name):
    return CNNModel() if name == "cnn" else PixelModel(name)


def held_out(name, folder, groups):
    """Scores of every lesion from a fusion trained on the other folds.

    The threshold comes from an inner cross-validation over all of those folds, never from the held-out one."""
    ids, data = range(len(groups)), [Data(folder, cases) for cases in groups]
    curves = {}
    if name != "selector":
        for j, k in itertools.combinations(ids, 2):  # one model without folds j and k serves both
            model = make(name).fit(Data(folder, sum((groups[i] for i in ids if i not in (j, k)), [])))
            curves[j, k], curves[k, j] = (curve(data[i], model.predict(data[i])) for i in (j, k))
    results = {}
    for k in ids:
        rest = Data(folder, sum((groups[i] for i in ids if i != k), []))
        if name == "selector":
            scores, note = Selector().fit(rest).scores(data[k]), ""
        else:
            threshold = best_threshold([curves[j, k] for j in ids if j != k])
            scores = data[k].masks_to_scores(make(name).fit(rest).predict(data[k]), threshold)
            note = f" threshold {threshold:.2f}"
        print(f"  {name} fold {k}: F {f_measure(scores):.4f}, "
              f"Mask R-CNN {f_measure(data[k].score('maskrcnn')):.4f}{note}", flush=True)
        results.update({tuple(i[:3].astype(int)): s for i, s in zip(data[k].info, scores)})
    return results


def compare(cases, scores, baseline, repeats=4000):
    """Difference in F-measure with a 95% interval from resampling cases."""
    names = np.unique(cases)
    sums = [np.array([s[cases == c].sum(0) for c in names]) for s in (scores, baseline)]
    counts = np.array([(cases == c).sum() for c in names])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(repeats):
        pick = rng.integers(0, len(names), len(names))
        draws.append(np.subtract(*(f_measure(s[pick].sum(0)[None] / counts[pick].sum()) for s in sums)))
    return f_measure(scores) - f_measure(baseline), *np.percentile(draws, [2.5, 97.5])


def report(name, cases, scores, baseline):
    d, p, r = scores.mean(0)
    gain, low, high = compare(cases, scores, baseline)
    print(f"{name}: dice {d:.4f} precision {p:.4f} recall {r:.4f} F {f_measure(scores):.4f}"
          f" | F minus Mask R-CNN {gain:+.4f} ({low:+.4f} to {high:+.4f})", flush=True)


def develop(args):
    folder = args.out / "features"
    groups = [g for k, g in enumerate(folds()) if not args.folds or k in args.folds]
    data = Data(folder, sum(groups, []))
    cases, keys = data.info[:, 0], [tuple(i[:3].astype(int)) for i in data.info]
    baseline = data.score("maskrcnn")
    held = {name: held_out(name, folder, groups) for name in args.methods}
    for method in METHODS:
        report(method, cases, data.score(method), baseline)
    report("vote", cases, vote(data), baseline)
    for name, scores in held.items():
        scores = np.array([scores[k] for k in keys])
        report(name, cases, scores, baseline)
        np.savez(args.out / f"develop_{name}.npz", info=data.info, scores=scores)


def final(args):
    """The fusion trained on all training cases, with its threshold from cross-validation."""
    folder, groups, curves = args.out / "features", folds(), []
    for k, group in enumerate(groups):
        data = Data(folder, group)
        model = make(args.method).fit(Data(folder, sum((g for j, g in enumerate(groups) if j != k), [])))
        curves.append(curve(data, model.predict(data)))
    threshold = best_threshold(curves)
    print(f"threshold {threshold:.2f}")
    return make(args.method).fit(Data(folder, TRAIN)), threshold


def export(args):
    """The final gradient boosting classifier, for the website."""
    import joblib
    model, threshold = final(args)
    joblib.dump({"classifier": model.model, "threshold": threshold}, BOOSTING, compress=3)


def masks(args):
    """One image per test lesion, as stored in LiTS17, from the published classifier."""
    import joblib
    saved = joblib.load(BOOSTING)
    with zipfile.ZipFile(args.out / "test_masks.zip", "w") as archive:
        for case in TEST:
            data = Data(args.out / "features_test", [case])
            probability = saved["classifier"].predict_proba(data.table())[:, 1]
            for i, a, b, chosen in data.outlines(probability, saved["threshold"]):
                image = np.zeros((512, 512), np.uint8)
                image[tuple(data.places[a:b][chosen].T)] = 255
                z, nodule = data.info[i, 1:3].astype(int)
                png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_BILEVEL, 1, cv2.IMWRITE_PNG_COMPRESSION, 9])[1]
                archive.writestr(f"{case}_{z}_{nodule}.png", png.tobytes())


def test(args):
    folder = args.out / "features"
    target = Data(args.out / "features_test", TEST)
    cases, baseline = target.info[:, 0], target.score("maskrcnn")
    if args.method == "vote":
        scores = vote(target)
    else:
        model, threshold = final(args)
        scores = target.masks_to_scores(model.predict(target), threshold)
    print(f"{len(cases)} lesions")
    for method in METHODS:
        report(method, cases, target.score(method), baseline)
    report("selector", cases, Selector().fit(Data(folder, TRAIN)).scores(target), baseline)
    if args.method != "vote":
        report("vote", cases, vote(target), baseline)
    report(f"fusion ({args.method})", cases, scores, baseline)
    np.savez(args.out / f"test_{args.method}.npz", info=target.info, scores=scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["features", "develop", "test", "export", "masks"])
    ap.add_argument("--lits")
    ap.add_argument("--out", type=Path, default=Path("results/crossval"))
    ap.add_argument("--test", action="store_true", help="features of the test cases")
    ap.add_argument("--folds", type=int, nargs="*", choices=range(FOLDS), help="only these folds, for a quick check")
    ap.add_argument("--methods", nargs="*", default=["selector", "logistic", "boosting", "cnn"])
    ap.add_argument("--method", default="boosting", choices=["vote", "logistic", "boosting", "cnn"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.step == "features" and not args.lits:
        ap.error("--lits is needed for this step")
    globals()[args.step](args)


if __name__ == "__main__":
    main()
