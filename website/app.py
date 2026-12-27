"""Website: open a CT scan, click a tumour to outline it, or find tumours automatically, and download the mask.

python website/app.py --weights website/weights     then open http://127.0.0.1:5000

For research only, not for medical use.
"""
import argparse
import io
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

from engine import Engine

SIZE = 512
MOST_SCANS = 2  # kept in memory; an 800-slice scan takes about 400 MB
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3
scans, engine = {}, None


class BadScan(ValueError):
    pass


class Scan:
    """Slices in the orientation of the training scans: spine at the bottom, liver on the left."""

    def __init__(self, path, name):
        image = nib.load(path)
        if len(image.shape) != 3:
            raise BadScan("需要 3D 的 CT 檔案")
        self.name, self.image_shape, self.affine = name, image.shape, image.affine
        self.turn = nib.orientations.ornt_transform(nib.io_orientation(image.affine),
                                                    nib.orientations.axcodes2ornt("LPS"))
        data = np.clip(np.asarray(image.dataobj, dtype=np.float32), -32000, 32000).round().astype(np.int16)
        data = nib.orientations.apply_orientation(data, self.turn).transpose(2, 1, 0)
        zooms = np.empty(3)
        zooms[self.turn[:, 0].astype(int)] = image.header.get_zooms()[:3]
        self.plane = data.shape[1:]
        if self.plane[0] != self.plane[1]:
            raise BadScan("切片必須是正方形的橫斷面")
        if self.plane[0] != SIZE:
            data = np.stack([cv2.resize(s, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) for s in data])
        self.slices = np.ascontiguousarray(data)
        self.spacing = [float(z) for z in zooms]
        self.pixel = self.spacing[0] * self.spacing[1] * (self.plane[0] / SIZE) ** 2  # mm2
        self.lock = threading.RLock()
        self.flips = [False, False]  # up-down, left-right
        self.livers, self.masks, self.progress = {}, {}, None

    def flip(self, axis):
        with self.lock:
            self.slices = np.ascontiguousarray(np.flip(self.slices, axis + 1))
            self.flips[axis] = not self.flips[axis]
            self.livers, self.masks = {}, {}

    def liver(self, z):
        with self.lock:
            if z not in self.livers:
                self.livers[z] = np.packbits(engine.liver(self.slices[z]))
            return np.unpackbits(self.livers[z]).reshape(SIZE, SIZE) > 0

    def add(self, z, mask):
        self.masks.setdefault(z, []).append(np.packbits(mask))

    def mask(self, z):
        total = np.zeros(SIZE * SIZE // 8, np.uint8)
        for part in self.masks.get(z, []):
            total |= part
        return np.unpackbits(total).reshape(SIZE, SIZE) > 0

    def find_all(self):
        try:
            for z in range(len(self.slices)):
                with self.lock:
                    found = engine.detect(self.slices[z], self.liver(z))
                    if found.any():
                        self.add(z, found)
                self.progress = {"done": z + 1, "total": len(self.slices), "running": True}
            self.progress = {**self.progress, "running": False}
        except Exception as error:
            app.logger.exception("automatic detection failed")
            self.progress = {"done": 0, "total": len(self.slices), "running": False, "error": type(error).__name__}

    def download(self):
        """Mask with the geometry of the opened file."""
        volume = np.zeros((len(self.slices), *self.plane), np.uint8)
        with self.lock:
            for z in self.masks:
                mask = self.mask(z)
                for axis in (0, 1):
                    if self.flips[axis]:
                        mask = np.flip(mask, axis)
                volume[z] = cv2.resize(mask.astype(np.uint8), self.plane[::-1], interpolation=cv2.INTER_NEAREST)
        back = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("LPS"),
                                               nib.io_orientation(self.affine))
        volume = nib.orientations.apply_orientation(volume.transpose(2, 1, 0), back)
        assert volume.shape == self.image_shape
        return nib.Nifti1Image(np.ascontiguousarray(volume), self.affine)

    def state(self, z=None):
        with self.lock:
            result = {"name": self.name, "slices": len(self.slices), "spacing": self.spacing, "progress": self.progress,
                      "marked": sorted(k for k, v in self.masks.items() if v)}
            if z is not None:
                pixels = int(self.mask(z).sum())
                result.update(z=z, pixels=pixels, area=round(pixels * self.pixel, 1))
            return result


def scan_or_404(key):
    return scans.get(key) or abort(404)


def slice_number(scan, z):
    if not isinstance(z, int) or not 0 <= z < len(scan.slices):
        abort(400)
    return z


def png(image):
    return send_file(io.BytesIO(cv2.imencode(".png", image)[1].tobytes()), mimetype="image/png", max_age=0)


def layer(mask, color, outline_only=False):
    """Transparent picture of a mask: a light fill and a solid outline."""
    image = np.zeros((SIZE, SIZE, 4), np.uint8)
    if not outline_only:
        image[mask] = (*color, 80)
    lines = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(image, lines, -1, (*color, 255), 1)
    return image


@app.get("/favicon.ico")
def icon():
    return "", 204


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/scan")
def upload():
    file = request.files.get("file")
    name = Path(file.filename or "").name if file else ""
    suffix = next((s for s in (".nii.gz", ".nii") if name.lower().endswith(s)), None)
    if not suffix:
        return jsonify(error="請選擇 .nii 或 .nii.gz 檔案"), 400
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"scan{suffix}"
        file.save(path)
        try:
            scan = Scan(path, name)
        except BadScan as error:
            return jsonify(error=str(error)), 400
        except Exception:
            app.logger.exception("could not read the scan")
            return jsonify(error="無法讀取這個檔案，請確認它是完整的 NIfTI 檔"), 400
    while len(scans) >= MOST_SCANS:
        scans.pop(next(iter(scans)))
    key = uuid.uuid4().hex
    scans[key] = scan
    return jsonify(id=key, **scan.state())


@app.get("/api/scan/<key>/<int:z>")
def state(key, z):
    scan = scan_or_404(key)
    return jsonify(scan.state(slice_number(scan, z)))


@app.get("/api/scan/<key>/<int:z>/image.png")
def image(key, z):
    scan = scan_or_404(key)
    level, width = request.args.get("level", 40, float), max(request.args.get("width", 400, float), 1)
    ct = scan.slices[slice_number(scan, z)].astype(np.float32)
    return png(np.uint8(np.clip((ct - level) / width + 0.5, 0, 1) * 255))


@app.get("/api/scan/<key>/<int:z>/<any(tumor,liver):kind>.png")
def overlay(key, z, kind):
    scan = scan_or_404(key)
    slice_number(scan, z)
    if kind == "liver":
        return png(layer(scan.liver(z), (255, 200, 80), outline_only=True))
    with scan.lock:
        return png(layer(scan.mask(z), (60, 60, 255)))


@app.post("/api/scan/<key>/<any(click,detect,undo,clear):action>")
def edit(key, action):
    scan, data = scan_or_404(key), request.get_json()
    z, note = slice_number(scan, data.get("z")), None
    if scan.progress and scan.progress["running"]:
        return jsonify(error="整份掃描還在進行中，請稍候"), 409
    with scan.lock:
        if action == "click":
            x, y = data.get("x"), data.get("y")
            if not all(isinstance(v, int) and 0 < v < SIZE - 1 for v in (x, y)):
                abort(400)
            method = data.get("method", "fusion")
            if method not in ("fusion", "maskrcnn", "adaptive", "yolo"):
                abort(400)
            liver = engine.with_click(scan.liver(z), x, y)
            if liver is None:
                note = "點擊的位置離肝臟太遠，沒有圈選"
            else:
                mask = engine.outline(scan.slices[z], liver, x, y)[method]
                if mask.any():
                    scan.add(z, mask)
                else:
                    note = "這個位置沒有找到腫瘤"
        elif action == "detect":
            found = engine.detect(scan.slices[z], scan.liver(z))
            if found.any():
                scan.add(z, found)
            else:
                note = "這張切片沒有偵測到腫瘤"
        elif action == "undo" and scan.masks.get(z):
            scan.masks[z].pop()
        elif action == "clear":
            scan.masks.pop(z, None)
        return jsonify(note=note, **scan.state(z))


@app.post("/api/scan/<key>/detect-all")
def detect_all(key):
    scan = scan_or_404(key)
    request.get_json()
    with scan.lock:
        if not (scan.progress and scan.progress["running"]):
            scan.progress = {"done": 0, "total": len(scan.slices), "running": True}
            threading.Thread(target=scan.find_all, daemon=True).start()
    return jsonify(scan.state())


@app.post("/api/scan/<key>/flip")
def flip(key):
    scan, axis = scan_or_404(key), request.get_json().get("axis")
    if axis not in (0, 1):
        abort(400)
    if scan.progress and scan.progress["running"]:
        return jsonify(error="整份掃描還在進行中，請稍候"), 409
    scan.flip(axis)
    return jsonify(scan.state())


@app.get("/api/scan/<key>/mask.nii.gz")
def download(key):
    scan = scan_or_404(key)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mask.nii.gz"
        nib.save(scan.download(), path)
        content = io.BytesIO(path.read_bytes())
    name = scan.name.removesuffix(".gz").removesuffix(".nii")
    return send_file(content, mimetype="application/gzip", as_attachment=True, download_name=f"{name}_tumor.nii.gz")


def main():
    global engine
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=Path(__file__).parent / "weights")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    print("loading the networks ...", flush=True)
    engine = Engine(args.weights)
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    app.run("127.0.0.1", args.port, threaded=True)  # this computer only: there are no user accounts


if __name__ == "__main__":
    main()
