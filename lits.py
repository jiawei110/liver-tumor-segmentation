"""LiTS17 loading, preprocessing, lesion lookup and the metrics used in the project."""
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from scipy.ndimage import uniform_filter

HERE = Path(__file__).parent
SPLITS = {"8to2": "test", "2to8": "train"}  # evaluated cases: 103-130 or 0-102
# No tumour, or left out of the original experiments.
EXCLUDED = {32, 34, 38, 41, 47, 87, 88, 89, 91, 105, 106, 114, 115, 119}
MIN_LESION_PIXELS = 6


def cases(mode):
    return [c for c in (range(103, 131) if mode == "8to2" else range(103)) if c not in EXCLUDED]


def load_lesions(mode, filename=None):
    """{case: [(slice, nodule_no, x, y)]}; slice is the 0-based NIfTI index of the ground truth."""
    lesions = defaultdict(list)
    with open(HERE / "data" / (filename or f"lesions_{SPLITS[mode]}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            lesions[int(r["case"])].append(tuple(int(r[k]) for k in ("slice", "nodule_no", "x", "y")))
    return lesions


def open_case(root, case):
    for suffix in (".nii", ".nii.gz"):
        volume = Path(root) / f"volume-{case}{suffix}"
        if volume.exists():
            return nib.load(volume), nib.load(Path(root) / f"segmentation-{case}{suffix}")
    raise FileNotFoundError(f"volume-{case}.nii(.gz) not found in {root}")


def read_slice(image, z):
    """One axial slice as float64, transposed (same as np.flip(np.rot90(a, 1), 0))."""
    return np.ascontiguousarray(np.asarray(image.dataobj[:, :, z], dtype=np.float64).T)


def normalize(ct):
    return (np.clip(ct, -160, 240) + 160) / 400


def window_30_150(ct):
    """Windowing used by the '_wd' liver weights (width 30, centre 150)."""
    return (np.clip((ct - 135.0) / 30.0, 0, 1) * 255).astype("uint8")


def liver_crop(ct, labels):
    """256x256 network input with everything outside the ground-truth liver set to 0."""
    image = np.float32(cv2.resize(normalize(ct), (256, 256)))
    liver = np.uint8(cv2.resize(labels, (256, 256)))
    return image * (liver > 0)


def upright(image, case):
    """Turn a slice of cases 0-52 and 68-82, stored upside down, to the orientation of the others.

    The file headers are wrong for some cases. Doing it twice gives the stored orientation again.
    """
    if case <= 52:
        return image[::-1]
    if 68 <= case <= 82:
        return image[::-1, ::-1]
    return image


def jpg_crop(ct, labels, case, oriented):
    """Input of the segmentation_models networks: HU 0-255, liver only, stored as jpg, 256x256x3."""
    image = np.ascontiguousarray((np.clip(ct, 0, 255) * (labels > 0)).astype(np.uint8))
    if oriented:
        image = np.ascontiguousarray(upright(image, case))
    encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[1::2, 1::2]  # tf.image.resize(..., "nearest")
    return np.float32(image) / 255


def component_at(mask, x, y):
    """4-connected component of a binary mask that contains (x, y); empty if there is none."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return (labels == labels[y, x]) & (labels[y, x] > 0)


def _upsample_matrix(n=256, factor=2):
    pos = np.linspace(0, n - 1, n * factor)
    low = np.minimum(pos.astype(int), n - 2)
    m = np.zeros((n * factor, n))
    m[np.arange(len(pos)), low] = 1 - (pos - low)
    m[np.arange(len(pos)), low + 1] = pos - low
    return m


_UP = _upsample_matrix()


def enlarge(binary):
    """256 -> 512: bilinear upsampling, 4x4 mean filter, threshold 0.2."""
    return uniform_filter(_UP @ binary.astype(np.float64) @ _UP.T, size=4) >= 0.2


def scores(truth, pred):
    """dice, precision, recall for one lesion or slice (0 when the denominator is 0)."""
    inter, t, p = int((truth & pred).sum()), int(truth.sum()), int(pred.sum())
    return (2 * inter / (t + p) if t + p else 0.0, inter / p if p else 0.0, inter / t if t else 0.0)
