# Liver Tumor Segmentation

A graduation project by a team of four at the National University of Kaohsiung. A doctor clicks a liver tumor on a CT slice, and the system outlines the tumor on that slice. The aim is to replace outlining by hand, which is slow, when preparing training data. The project also includes a model that outlines tumors without a click.

![Pipeline. One click: liver segmentation, then adaptive thresholding, click-anchored Mask R-CNN and YOLOv8 in parallel, then pixel-wise fusion. Fully automatic: liver segmentation, then YOLOv8](images/pipeline.png)

*Overview of the system. The CT images are drawings, not patient data.*

[Demo video](https://youtu.be/Ki3aVb2vbBc) · [Project report (Chinese)](docs/project-report.pdf) · [Poster (Chinese)](images/poster.png) · [Full details](docs/details.md)

## Main contributions

- **Improved Mask R-CNN (click-anchored).** It searches only around the click and combines the overlapping predictions, trusting pixels near the click more. **F-measure 0.758**, against 0.618 for a standard Mask R-CNN, or 0.660 if the standard one also uses the click to choose and merge its detections.
- **Adaptive thresholding.** Two regression models set a brightness threshold for each tumor from the clicked point. **F-measure 0.710.**
- **Pixel-wise fusion (new in 2026).** A trained model combines adaptive thresholding, the improved Mask R-CNN and YOLOv8 for every pixel. **F-measure 0.783**, the best result with one click.
- **Fully automatic model.** YOLOv8 outlines tumors without a click. **F-measure 0.617**, the highest of the five original networks. It was tested on other scans, so this score is not comparable with the ones above.

**What is original and what is new:** the click-anchored Mask R-CNN, adaptive thresholding, a rule-based fusion and the automatic YOLOv8 come from the original project. Some of its files are lost, so in 2026 we rebuilt the one-click methods from the report and measured them again. The pixel-wise fusion and the current website were added in 2026.

## Results

All scores are on the public [LiTS17 dataset](https://arxiv.org/abs/1901.04056) of liver CT scans.

- **Lesion:** one tumor on one slice. A tumor that appears on 10 slices counts as 10 lesions and needs 10 clicks.
- **Precision:** how much of the predicted area is tumor. **Recall:** how much of the tumor is found. Both are averaged over all lesions.
- **F-measure:** combines the average precision and recall into one score, 2PR / (P + R). 1 is perfect.

**No model was trained on the test scans.** The labels of the test scans provide the clicked points, the liver outline and the true tumor outlines to compare with. [How the scores are computed](docs/details.md#terms-and-data)

### One click (measured in 2026)

Trained on 23 scans, tested on 92 other scans (9,298 lesions):

| Method | Precision | Recall | F-measure |
|---|---|---|---|
| **Pixel-wise fusion (new)** | **0.734** | **0.840** | **0.783** |
| Improved Mask R-CNN (click-anchored) | 0.753 | 0.763 | 0.758 |
| Rule-based fusion of the original project, rebuilt | 0.713 | 0.749 | 0.730 |
| Adaptive thresholding | 0.658 | 0.770 | 0.710 |
| Standard Mask R-CNN, click also used to merge detections | 0.653 | 0.669 | 0.660 |
| Standard Mask R-CNN | 0.591 | 0.647 | 0.618 |
| U-Net | 0.488 | 0.671 | 0.565 |
| YOLOv8 | 0.443 | 0.557 | 0.493 |

- **The new fusion is 0.026 better than the improved Mask R-CNN alone** (95% confidence interval 0.016 to 0.036, computed before rounding). It was chosen by cross-validation on the training scans.
- **The improved Mask R-CNN misses far fewer lesions: 0.2%, against 21.8% for the standard network.** Counting every outline that is almost entirely wrong (Dice overlap below 0.1), it is 3.5% against 23.7%.
- **Small tumors gain the most.** For the smallest quarter of the lesions, the F-measure of Mask R-CNN rises from 0.280 to 0.590. [Full comparison](docs/details.md#click-anchored-and-standard-mask-r-cnn-december-2026)

### Fully automatic (original networks)

Trained on about 80% of the scans, tested on 23 others (7,598 lesions). [Errors in the original evaluation](docs/details.md#errors-in-the-original-evaluation) are corrected:

| Network | Precision | Recall | F-measure |
|---|---|---|---|
| **YOLOv8** | **0.570** | **0.673** | **0.617** |
| U-Net | 0.549 | 0.643 | 0.592 |
| ResUNet | 0.527 | 0.660 | 0.586 |
| SE-ResNet152 U-Net | 0.535 | 0.608 | 0.569 |
| UNet++ | 0.507 | 0.534 | 0.520 |

**YOLOv8 is ahead of all four other networks,** by 0.026 to 0.098. None of the 95% confidence intervals includes 0. [Full comparison](docs/details.md#original-results-from-the-report)

## Try it

**Website.** A basic version, made in 2026, outlines a tumor with one click, looks for tumors automatically and saves the result. It finds the liver itself from the CT scan ([Dice 0.951 per scan](docs/details.md#liver-network-december-2026)). It needs an NVIDIA GPU, its interface is in Chinese, and it is for research only. [How to run it](docs/details.md#website-december-2026)

**Scores.** You can check the scores of the rebuilt methods from their saved predictions, without a GPU, TensorFlow or any training. You need Python 3.10 to 3.12.

1. Download the [LiTS17 training scans](https://academictorrents.com/details/27772adef6f563a1ecc0ae19a528b956e6c803ce) (17 GB, about 50 GB unpacked). The dataset is not part of this repository and has its own license (CC BY-NC-ND 4.0).
2. Unpack `volume-N.nii` and `segmentation-N.nii` into one folder. For a first check, scan 1 is enough.
3. Install four packages (about 400 MB) and score scan 1. This takes a few seconds:

```
pip install -r requirements.txt
python rebuild.py score --lits /path/to/LITS17 --cases 1
```

The output should start like this. The columns are Dice, precision, recall and F-measure:

```
38 lesions; dice, precision, recall, F of the averages
adaptive_original_coefficients: 0.6772 0.6667 0.8578 0.7503
adaptive: 0.6757 0.6684 0.8557 0.7506
```

Leave out `--cases 1` to score all 92 test scans, which takes a few minutes.

- Weights: [rebuilt in 2026](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026) (YOLOv8, the improved Mask R-CNN and the networks of the website) and [original](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-v1) (U-Net family)
- [All steps to reproduce the scores](docs/details.md#reproduce-the-scores), including the new fusion
- [What each file does](docs/details.md#files)

## Limitations

- **The scores use help from the labels.** The click is the exact center of the tumor, and the liver outline is the true one. When the website finds the liver itself, the F-measure of the fusion is 0.764 instead of 0.783. Clicks away from the center were not tested.
- **Very small tumors remain difficult.** For 3.4% of the lesions, the outline of the fusion is almost entirely wrong (Dice below 0.1).
- **The original YOLOv8 weights are lost.** Its score of 0.617 comes from its saved predictions. The published replacement, trained again in 2026, scores 0.582, below U-Net and ResUNet.
- **Training on the outlines is not tested yet.** The outlines are meant to become training data for the automatic model, but we have not measured how well that works.
- **One dataset and one training run per network.** We have not tested other hospitals or scanners, or how much the scores change between training runs.
