# Liver Tumor Segmentation

A graduation project by a team of four at the National University of Kaohsiung. The doctor clicks a liver tumor once in a CT scan, and the system outlines it. The outlines then become training data for a model that finds liver tumors with no manual input.

![Start page of the system](images/liver-home.jpg)

[Demo video](https://youtu.be/Ki3aVb2vbBc) · [Project report (Chinese)](docs/project-report.pdf) · [Poster (Chinese)](images/poster.png) · [Full details](docs/details.md)

## Main contributions

- **One-click outlining.** One click on a tumor replaces outlining it by hand.
- **Improved Mask R-CNN (click-anchored).** It proposes boxes only around the click, then merges the overlapping predictions pixel by pixel, weighted by the distance to the click. **F-measure 0.758, against 0.618 for a standard Mask R-CNN (+0.140).** The main reason is that it misses far fewer of the clicked tumors: **0.2% instead of 21.8%**.
- **Adaptive thresholding.** Two regression models set the HU threshold for each tumor from the clicked point. **F-measure 0.710.**
- **Pixel-wise fusion (new in 2026).** A trained model combines adaptive thresholding, the improved Mask R-CNN and YOLOv8 for every pixel. **F-measure 0.783, which is 0.026 above the improved Mask R-CNN alone.**
- **Fully automatic model.** YOLOv8 finds the tumors without a click. **F-measure 0.617, the best of five networks** (tested on other cases, so not comparable with the scores above).

**How it works:** the doctor clicks a tumor → the system separates the liver → the three methods each outline the tumor → the fusion merges them into one training image.

## Results

All scores are on the public LiTS17 dataset. **Bold rows are our main methods.**

### New results (2026)

The program behind the original fusion is lost. We rebuilt it from the report and then designed a better fusion. Trained on 23 cases, tested on 92 cases (9,298 lesions):

| Method | Precision | Recall | F-measure |
|---|---|---|---|
| **Pixel-wise fusion (new)** | **0.734** | **0.840** | **0.783** |
| **Improved Mask R-CNN (click-anchored)** | **0.753** | **0.763** | **0.758** |
| **Fusion rule of the report, rebuilt** | **0.713** | **0.749** | **0.730** |
| **Adaptive thresholding** | **0.658** | **0.770** | **0.710** |
| Standard Mask R-CNN | 0.591 | 0.647 | 0.618 |
| U-Net, original weights, evaluation errors corrected | 0.488 | 0.671 | 0.565 |
| YOLOv8 | 0.443 | 0.557 | 0.493 |

The gain of the new fusion over the improved Mask R-CNN is +0.026 (95% interval +0.016 to +0.036; computed before rounding).

**Why the improved Mask R-CNN is better.** A standard Mask R-CNN does not know where the doctor clicked, so it searches the whole image and often finds nothing at that point.

| | Standard | **Improved** |
|---|---|---|
| Clicked tumors missed | 21.8% | **0.2%** |
| F-measure, smallest quarter of the tumors (up to 95 pixels) | 0.280 | **0.590** |
| F-measure, largest quarter (over 1,041 pixels) | 0.782 | **0.793** |

- **Fewer missed tumors explain 96% of the gain** in average Dice.
- **Small tumors gain the most:** the smallest quarter accounts for 62% of the gain.
- When both networks find the tumor, they outline it about equally well (F-measure 0.790 and 0.795).

[Full comparison](docs/details.md#click-anchored-and-standard-mask-r-cnn-december-2026)

Notes on all scores of this section:

- The clicked point and the liver outline come from the dataset labels.
- The test cases were never used to train the models. The new fusion and its settings were chosen by cross-validation on the training cases only.

### Original results (project report)

| Setting | Method | Precision | Recall | F-measure |
|---|---|---|---|---|
| One click, about 20% of the cases for training | **Fusion of the three methods** | **0.711** | **0.742** | **0.726** |
| | U-Net | 0.463 | 0.650 | 0.540 |
| Fully automatic, about 80% of the cases for training | **YOLOv8** | **0.570** | **0.673** | **0.617** |

The original fusion score cannot be checked, because its files are lost. We also found [four errors in the original evaluation](docs/details.md#four-errors-in-the-original-evaluation). The table shows the scores as reported.

**YOLOv8 is the best network for the fully automatic setting, also after correcting these errors.** Tested on 23 cases (7,598 lesions):

| Network | Precision | Recall | F-measure | YOLOv8 is ahead by (95% interval) |
|---|---|---|---|---|
| **YOLOv8** | **0.570** | **0.673** | **0.617** | |
| U-Net | 0.549 | 0.643 | 0.592 | +0.026 (+0.007 to +0.047) |
| ResUNet | 0.527 | 0.660 | 0.586 | +0.032 (+0.012 to +0.069) |
| SE-ResNet152 U-Net | 0.535 | 0.608 | 0.569 | +0.049 (+0.018 to +0.102) |
| UNet++ | 0.507 | 0.534 | 0.520 | +0.098 (+0.059 to +0.164) |

The YOLOv8 scores come from the saved predictions of the original network, whose weights are lost. The replacement weights from 2026 [score lower (0.582)](docs/details.md#website-december-2026).

## Try it

With Python 3.10 or 3.11 and the LiTS17 training cases, this scores the rebuilt methods without any training:

```
pip install -r requirements.txt
python rebuild.py score --lits /path/to/LITS17
```

**Website.** A new basic version outlines a tumor with one click, finds tumors automatically and saves the mask. It finds the liver itself from the CT scan ([whole-scan Dice 0.951](docs/details.md#liver-network-december-2026)). It needs an NVIDIA GPU and is for research only. [How to run it](docs/details.md#website-december-2026)

- Weights: [rebuilt in 2026](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026) (YOLOv8, the improved Mask R-CNN and the networks of the website) and [original](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-v1) (U-Net family)
- [All steps to reproduce the scores](docs/details.md#reproduce-the-scores), including the new fusion
- [What each file does](docs/details.md#files)
