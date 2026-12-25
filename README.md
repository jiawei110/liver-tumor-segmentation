# Liver Tumor Segmentation

A graduation project by a team of four at the National University of Kaohsiung. It helps doctors outline liver tumors in CT scans.

The doctor clicks a tumor once, and the system outlines it. The outlines then become training data for a model that finds liver tumors with no manual input.

![Start page of the system](images/liver-home.jpg)

## How it works

1. The doctor clicks a tumor in a CT image.
2. The system separates the liver from the rest of the image.
3. Adaptive thresholding, an anchor-based Mask R-CNN and YOLO each look for the tumor.
4. The three results are merged into one training image.

Demo video: https://youtu.be/Ki3aVb2vbBc

Project report (in Chinese): [docs/project-report.pdf](docs/project-report.pdf)

<a href="images/poster.png"><img src="images/poster.png" alt="Project poster, in Chinese" width="480"></a>

## Results

All scores are on the public LiTS17 dataset, averaged over lesions (one tumour in one slice). F-measure is computed from the average precision and recall, as in the report. "Reproduced" means that recomputing the scores gave the reported values, to within 0.001 of the project's result tables or to the precision of the chart.

### Semi-supervised setting: train on about 20% of the cases, test on 0-102 (report, figure 9)

| Method | Precision | Recall | F-measure | Status |
|---|---|---|---|---|
| **Fusion of the three methods** | 0.711 | 0.742 | 0.726 | not reproduced, files missing |
| YOLOv8 | 0.52 | 0.54 | 0.53 | not reproduced, files missing |
| U-Net | 0.463 | 0.650 | 0.540 | reproduced |
| ResUNet | 0.519 | 0.541 | 0.530 | reproduced |
| UNet++ | 0.485 | 0.420 | 0.450 | reproduced |
| SE-ResNet152 U-Net | 0.261 | 0.312 | 0.284 | reproduced, but wrong: 0.493 / 0.598 / 0.541 after correction (see below) |

### Fully automatic setting: train on about 80% of the cases, test on 103-130 (report, figure 10)

| Method | Precision | Recall | F-measure | Status |
|---|---|---|---|---|
| **YOLOv8** | 0.570 | 0.673 | 0.617 | reproduced from saved predictions, not from weights |
| U-Net | 0.536 | 0.630 | 0.579 | reproduced |
| SE-ResNet152 U-Net | 0.539 | 0.596 | 0.566 | reproduced |
| ResUNet | 0.562 | 0.496 | 0.527 | reproduced |
| UNet++ | 0.528 | 0.413 | 0.464 | reproduced |

### Adaptive thresholding alone (test on 103-130)

Precision 0.724, recall 0.742, dice 0.629. The report gives no separate score for this method. With the HU error below corrected: 0.693, 0.786 and 0.650.

## Missing files

These parts of the project have not been found yet. We are looking for them.

| Missing | What it blocks |
|---|---|
| Fusion program, and its scores per lesion | the fusion result, 0.711 / 0.742 / 0.726 |
| YOLOv8 weights or predictions, 20% training split | the YOLOv8 row of figure 9, and the fusion |
| Mask R-CNN weights for the 20% training split, and its score threshold | the fusion |
| Clicked points and HU values used by adaptive thresholding on cases 0-102 | the fusion |
| YOLOv8 weights, 80% training split | running the model on new scans (the saved predictions are here) |
| Source code of the final website | the website shown in the demo video |

Mask R-CNN weights and code exist, but which training split they belong to is not confirmed, so they are not included.

## What is in this repository

| File | Purpose |
|---|---|
| `evaluate.py` | scores of one trained U-Net type network |
| `evaluate_click.py` | scores of adaptive thresholding and YOLOv8 |
| `train.py` | train one U-Net type network |
| `models.py`, `lits.py` | networks; data loading, preprocessing and metrics |
| `data/lesions_test.csv`, `data/lesions_train.csv` | lesion centre points (the "click" of the doctor), made from the LiTS17 labels |
| `data/lesions_adaptive_test.csv` | the points used for adaptive thresholding |
| `data/yolo_8to2_labels.zip` | YOLOv8 predictions for cases 103-130 |
| `data/runs.json` | weight file, settings and reported scores of every run |

## Reproduce the scores

1. Install Python 3.10 or 3.11 and run `pip install -r requirements.txt`.
2. Download the 131 LiTS17 training cases and put `volume-N.nii` and `segmentation-N.nii` in one folder.
3. Run adaptive thresholding or YOLOv8. They need no weights:

```
python evaluate_click.py --lits /path/to/LITS17 --method adaptive
python evaluate_click.py --lits /path/to/LITS17 --method yolo
```

4. The other networks need trained weights. Download them from the [Trained weights release](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-v1) into one folder. It holds the 8 networks of figures 9 and 10. The weights of the other runs in `data/runs.json` are not published.

```
python evaluate.py --lits /path/to/LITS17 --weights /path/to/weights --run unet_8to2_e100
```

"8to2" trains on cases 0-102 and tests on 103-130. "2to8" is the reverse. The input is cropped with the ground-truth liver, and a prediction counts only if it is connected to the lesion's centre point.

The table shows the threshold with the best dice of each run. The report used 0.1 for U-Net and 0.5 for the others.

| Run | Threshold | Reported dice / precision / recall | Recomputed | With `--aligned` (dice) |
|---|---|---|---|---|
| `seresnet152_8to2` | 0.2 | 0.5330 / 0.5350 / 0.6082 | 0.5330 / 0.5351 / 0.6081 | same input |
| `unet_8to2_e100` | 0.1 | 0.5344 / 0.5362 / 0.6299 | 0.5344 / 0.5363 / 0.6299 | 0.5484 |
| `resunet_8to2_e75` | 0.1 | 0.5307 / 0.5160 / 0.6467 | 0.5307 / 0.5160 / 0.6467 | 0.5434 |
| `seresunet_8to2_e50_val` | 0.2 | 0.4856 / 0.4887 / 0.5715 | 0.4856 / 0.4888 / 0.5715 | 0.4982 |
| `unetpp_8to2_e20` | 0.1 | 0.4787 / 0.4951 / 0.5268 | 0.4788 / 0.4951 / 0.5268 | 0.4909 |
| `unet_2to8_e100` | 0.1 | 0.4909 / 0.4627 / 0.6496 | 0.4909 / 0.4628 / 0.6497 | not run |
| `resunet_2to8_e100` | 0.5 | 0.4920 / 0.5190 / 0.5411 | 0.4920 / 0.5190 / 0.5412 (case 90 left out, as in the original run) | not run |
| `unetpp_2to8_e100` | 0.1 | 0.4592 / 0.4748 / 0.5172 | 0.4591 / 0.4748 / 0.5171 | not run |
| `seresunet_2to8_e70` | 0.2 | 0.4534 / 0.4200 / 0.6653 | 0.4536 / 0.4202 / 0.6653 | not run |
| `seresnet152_2to8` | 0.5 | 0.2573 / 0.2605 / 0.3119 | 0.2572 / 0.2603 / 0.3119 | 0.4889 |
| `liver_unet_2to8_e25` | 0.5 | 0.8073 / 0.8269 / 0.8152 | 0.8073 / 0.8269 / 0.8152 | not affected |

`data/runs.json` holds the other runs and thresholds.

### Three errors in the original evaluation

By default the scripts repeat the original evaluation, including these errors. `evaluate.py --aligned` corrects the first two, and `evaluate_click.py --fixed` corrects the third.

- **Slice offset.** For U-Net, ResUNet, UNet++ and SE-ResUNet, the tumour prediction came from the slice after the one the ground truth came from. For the four 8to2 runs in the table, this made the reported dice 0.012 to 0.014 too low.
- **Orientation.** For `seresnet152_2to8`, the images of cases 0-52 and 68-82 were turned but their ground truth was not. With matching orientation the dice is 0.4889, not 0.2573.
- **HU overflow.** For adaptive thresholding, the HU values around the clicked point were stored as 8-bit integers, so 130 became -126 and the threshold came out too low. With the true values the dice is 0.6498, not 0.6291.

### Limits

- The original training had no random seed. `train.py` follows the original settings, but a new model will not give exactly the same scores.
- The original SE-ResNet152 script repeated training until the score on the test cases was high enough, so its test score is optimistic.
