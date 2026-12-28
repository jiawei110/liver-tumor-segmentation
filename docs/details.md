# Details

The full results, methods, limits and steps to reproduce them. For a short overview, see the [README](../README.md).

The page has three main parts. **Reproduction** explains the one-click methods and how we rebuilt them from the report. **New improvements** shows what was added afterwards. Both were made in December 2026. **Original results** holds the scores of the project from 2024 and the errors we found in them.

- [Terms and data](#terms-and-data)
- [Reproduction](#reproduction)
  - [Methods](#methods)
  - [Scores of the rebuild](#scores-of-the-rebuild)
  - [What the report does not say](#what-the-report-does-not-say)
- [New improvements](#new-improvements)
  - [Click-anchored and standard Mask R-CNN](#click-anchored-and-standard-mask-r-cnn)
  - [Pixel-wise fusion](#pixel-wise-fusion)
  - [Liver network](#liver-network)
  - [Website](#website)
- [Original results](#original-results)
  - [One click (report, figure 9)](#one-click-report-figure-9)
  - [Fully automatic (report, figure 10)](#fully-automatic-report-figure-10)
  - [Adaptive thresholding alone](#adaptive-thresholding-alone)
  - [Errors in the original evaluation](#errors-in-the-original-evaluation)
  - [Recomputed scores of the original runs](#recomputed-scores-of-the-original-runs)
  - [Lost files](#lost-files)
- [Run the code](#run-the-code)
  - [Reproduce the scores](#reproduce-the-scores)
  - [Files](#files)

## Terms and data

- **Scan:** one CT scan of the public LiTS17 dataset (131 scans, numbered 0-130). The scripts and the data files call it a case.
- **Lesion:** one tumor on one slice. A tumor that appears on 10 slices counts as 10 lesions.
- **HU:** the unit of the values in a CT scan. It tells how strongly the tissue blocks X-rays: water is 0, air about -1000. Higher values look brighter.
- **Labels:** the liver and tumor outlines that come with the dataset. They count as the truth.
- **Precision and recall:** the share of the predicted area that is tumor, and the share of the tumor that is found. Both are computed for each lesion and then averaged.
- **F-measure:** 2PR / (P + R) of the average precision and recall, as in the report.
- **Dice:** the overlap with the true outline, computed for each lesion and then averaged. It is usually lower than the F-measure, which is computed from the two averages. For the liver, Dice is computed once for each whole scan.
- **95% interval:** the range of a score difference when the test scans are resampled at random. It does not cover the variation between training runs.
- **Validation scans:** scans used only to choose settings, not for training or testing. In the work of 2026 these are scans 86 and 90.
- **Cross-validation:** the training scans are split into five parts (folds). Each round trains without one part and tests on it.
- **Epoch and seed:** an epoch is one pass over the training data. The seed is the start value of the random choices in training.
- **"2to8" (20% training split):** trained on the 23 scans with tumors of 103-130, tested on 0-102. Used for the one-click methods.
- **"8to2" (80% training split):** trained on scans 0-102, tested on 103-130. Used for the fully automatic networks.
- **"Reproduced":** we ran the evaluation again and got the reported value (within 0.001, or as closely as we know it).
- **Scores "in the report":** the bar charts of the report (figures 9 and 10) show no numbers. The values here come from the chart data in the team's report files and from the project's result tables, which are not public.

**What is scored.** Unless stated otherwise, the liver outline and the clicked point (the center of the lesion) come from the LiTS17 labels, as in the original evaluation. No network was trained on its test scans. Only the predicted region at a lesion marked in the labels counts. **False detections elsewhere are not counted,** also for the fully automatic networks.

In the result tables, the row with the best F-measure is bold. Differences are computed before rounding.

## Reproduction

The files behind the original fusion are lost, so we rebuilt the one-click methods from the description in the report. **The scores are new results, not the original ones.**

### Methods

- **Adaptive thresholding.** Tumors usually have lower HU values than the liver around them.
  - One regression predicts the mean HU value of the tumor from the HU values of the clicked pixel and its four neighbors.
  - A second regression predicts the standard deviation of the HU values from the clicked pixel and the predicted mean.
  - The threshold is the mean plus half the standard deviation. The outline is the connected area around the click, inside the liver, whose HU values are not above the threshold. If this area is very small, the threshold is raised step by step.
- **Click-anchored Mask R-CNN.** A standard Mask R-CNN searches the whole slice for objects. Ours starts its search boxes only around the click. The overlapping predictions are merged: each pixel gets a score that depends on how many predictions cover it and how close it is to the click.
- **YOLOv8.** It searches the whole slice and does not see the click. The predicted region at the click is used.
- **Original fusion rule.** Start from adaptive thresholding. If its result is larger than 1,000 pixels, use YOLOv8. If YOLOv8 finds nothing at the clicked point, use Mask R-CNN.

### Scores of the rebuild

Trained on scans 103-130, validated on 86 and 90, tested on the other 92 scans of 0-102 (9,298 lesions):

| Method | Precision | Recall | F-measure | Dice | F-measure in the report |
|---|---|---|---|---|---|
| Original fusion rule, rebuilt | 0.713 | 0.749 | 0.730 | 0.642 | 0.726 |
| Adaptive thresholding | 0.658 | 0.770 | 0.710 | 0.599 | not given |
| YOLOv8 | 0.443 | 0.557 | 0.493 | 0.464 | 0.53 |
| **Click-anchored Mask R-CNN** | **0.753** | **0.763** | **0.758** | **0.681** | not given |
| U-Net, original weights, corrected | 0.488 | 0.671 | 0.565 | 0.515 | 0.54 |

- **The rebuilt fusion rule comes close to the report**, and it is well above YOLOv8 and U-Net, as the report says.
- **The click-anchored Mask R-CNN alone (F-measure 0.758) is better than the rebuilt fusion rule**, by 0.027 in F-measure (95% interval 0.019 to 0.035, resampling scans). The report does not give a score for Mask R-CNN alone, so we cannot tell whether this was also true of the original. A [new fusion](#pixel-wise-fusion) does better than both.
- **The rule picks** adaptive thresholding for 6,257 lesions, YOLOv8 for 2,213 and Mask R-CNN for 828.

### What the report does not say

We decided these points ourselves:

- **Adaptive thresholding.** The regression was fitted again on scans 103-130, because the original coefficients appear to come from scans 0-102, which are the test scans here.
- **YOLOv8.** The settings and the two validation scans come from another surviving experiment of the project.
- **Click-anchored Mask R-CNN:**
  - **Network:** rewritten in PyTorch, with a ResNet-50 that starts from public weights, trained on the photo dataset COCO.
  - **Boxes:** they start only from the 3 x 3 grid cells around the click, as in a surviving script of the project.
  - **Pixel score:** the report uses p = m * d, where m is the number of predictions that cover the pixel and d its distance to the click. Taken literally, this favors pixels far from the click. Here d falls from 1 at the click to 0 at the farthest predicted pixel.
  - **Chosen on the validation scans:** whether to use d, the threshold (a quarter of the predictions; the report gives none) and the overlap limit (0.99; the report removes boxes above 0.7).
- **Orientation.** LiTS17 stores scans 0-52 and 68-82 upside down compared with the training scans (68-82 also left to right), so they are turned before prediction. We found this after the first test. Before this correction the fusion scored 0.729 and Mask R-CNN 0.756. No other setting was changed after seeing the test scores.
- Each network was trained once, with one random seed.

## New improvements

This part shows what the click adds, and describes the new fusion, a better liver network and a new website.

### Click-anchored and standard Mask R-CNN

This shows what the click adds to Mask R-CNN. The standard network searches the whole slice and learns all of its lesions at once. Both networks use the same start weights, anchor sizes, learning rate, number of training steps (about 11,300) and training scans.

The standard network cannot use the click while it predicts, so the click is applied afterwards, in two ways:

- **Region at the click** (main comparison). The predicted region at the clicked point, as YOLOv8 and the U-Nets are scored.
- **Merged at the click.** Only detections that touch the click are kept. They are then merged like those of the click-anchored Mask R-CNN.

Scores on the 92 test scans (9,298 lesions):

| Method | Precision | Recall | F-measure | Gain of the click-anchored Mask R-CNN (95% interval) |
|---|---|---|---|---|
| **Click-anchored Mask R-CNN** | **0.753** | **0.763** | **0.758** | |
| Standard, region at the click | 0.591 | 0.647 | 0.618 | +0.140 (+0.106 to +0.180) |
| Standard, merged at the click | 0.653 | 0.669 | 0.660 | +0.098 (+0.068 to +0.132) |

The click-anchored Mask R-CNN is better in 84 of the 92 scans in both comparisons, by the F-measure of each scan.

**The main reason is that fewer lesions are missed**, above all small ones. A lesion counts as missed if the prediction at the click does not overlap it at all. The standard network is scored by the region at the click:

| Lesion size (pixels) | Missed, standard | Missed, click-anchored | F-measure, standard | F-measure, click-anchored | Share of the Dice gain |
|---|---|---|---|---|---|
| 6-95 | 51.3% | 0.2% | 0.280 | 0.590 | 62% |
| 96-325 | 16.9% | 0.2% | 0.635 | 0.763 | 28% |
| 326-1,041 | 9.6% | 0.1% | 0.737 | 0.800 | 12% |
| 1,042-13,976 | 9.5% | 0.3% | 0.782 | 0.793 | -2% |
| All | 21.8% (2,028) | 0.2% (19) | 0.618 | 0.758 | 100% |

Each size group holds about a quarter of the lesions. In the last column, 100% is the whole gain in average Dice, from 0.575 to 0.681. Each row shows how much of it comes from that size group. The largest lesions became slightly worse, so their share is negative.

- **A stricter count of failures gives the same picture.** The click-anchored Mask R-CNN always marks a 5 x 5 square at the click when it detects anything, which makes a complete miss unlikely. So we also count lesions with a very low Dice:

| Share of the lesions | Click-anchored | Standard, region at the click | Standard, merged at the click |
|---|---|---|---|
| Dice below 0.1 | 3.5% | 23.7% | 18.4% |
| Dice below 0.5 | 18.4% | 31.5% | 27.5% |

- **The same gain, split another way:** the lesions that the standard network misses account for 96% of it. On these 2,028 lesions the click-anchored Mask R-CNN reaches an F-measure of 0.626.
- **On lesions that both networks find, the outlines are about equally good**: F-measure 0.790 for the standard and 0.795 for the click-anchored Mask R-CNN.
- **Using the click only after detection is not enough.** It raises the F-measure of the standard network from 0.618 to 0.660, and 16.1% of the lesions are still missed. Using the click during training and detection raises it to 0.758.

What to keep in mind:

- The click-anchored Mask R-CNN has the click as extra input. The comparison shows the value of that input for one-click outlining. It does not show that the network would be better at finding tumors without a click.
- The settings of both networks were chosen on the validation scans 86 and 90. For the region at the click, the standard network did best with the lowest confidence cut-off we tried (0.05). An even lower one might raise its score slightly.
- Each network was trained once, with one random seed.

The scores of every lesion are in `data/standard/`.

### Pixel-wise fusion

In the [reproduction](#scores-of-the-rebuild), the original fusion rule scores below our click-anchored Mask R-CNN alone. We therefore designed a new fusion. **It is not part of the original project or its report.**

The original fusion rule picks one of the three methods for each lesion. The new fusion decides for every pixel: a gradient boosting classifier (a model made of many small decision trees) reads the outputs of all three methods, the HU values and the distance to the click, and predicts whether the pixel is tumor.

Scores on the 92 test scans (9,298 lesions):

| Method | Precision | Recall | F-measure | F-measure minus click-anchored Mask R-CNN (95% interval) |
|---|---|---|---|---|
| **Pixel-wise fusion (gradient boosting)** | **0.734** | **0.840** | **0.783** | **+0.026 (+0.016 to +0.036)** |
| Vote: pixels marked by at least two methods | 0.763 | 0.771 | 0.767 | +0.009 (+0.004 to +0.013) |
| Control: pick the best method for each lesion with a trained model | 0.727 | 0.791 | 0.758 | 0.000 (-0.005 to +0.006) |
| Click-anchored Mask R-CNN alone | 0.753 | 0.763 | 0.758 |  |
| Original fusion rule, rebuilt | 0.713 | 0.749 | 0.730 | -0.027 (-0.035 to -0.019) |

- **The new fusion beats the click-anchored Mask R-CNN alone** in 74 of the 92 scans, and in all four lesion size groups. Its Dice is 0.710, against 0.681.
- **The lead does not depend on a few large scans.** When every scan has the same weight, the F-measure is 0.780 against 0.747 (+0.033, 95% interval +0.024 to +0.043).
- **The gain comes from recall (+0.078).** Precision falls by 0.019, so the outlines include slightly more healthy tissue.
- **Combining pixels is what helps.** Picking one method for each lesion gives no gain, even with a trained model.

How it was chosen: we used cross-validation. YOLOv8 and Mask R-CNN were trained five more times, each time without one fifth of the 23 training scans, and the fusions were compared on the scans left out. The best one was fixed before any fusion of this section was scored on the test scans, and was then tested once.

| Cross-validation on the training scans | Precision | Recall | F-measure | F-measure minus click-anchored Mask R-CNN (95% interval) |
|---|---|---|---|---|
| **Pixel-wise fusion, gradient boosting (chosen)** | **0.772** | **0.776** | **0.774** | **+0.023 (+0.007 to +0.040)** |
| Vote | 0.798 | 0.741 | 0.769 | +0.018 (+0.010 to +0.024) |
| Small U-Net | 0.778 | 0.750 | 0.764 | +0.013 (-0.017 to +0.039) |
| Logistic regression | 0.749 | 0.777 | 0.763 | +0.012 (-0.016 to +0.036) |
| Control: pick one method per lesion | 0.761 | 0.751 | 0.756 | +0.005 (-0.002 to +0.016) |
| Click-anchored Mask R-CNN alone | 0.767 | 0.735 | 0.751 |  |

What to keep in mind:

- **The comparison was corrected once.** At first we chose the probability threshold on one fold only, and every trained pixel fusion scored below Mask R-CNN (gradient boosting 0.685). We then chose it on all remaining folds together. Both rounds used training scans only.
- **The test scans were kept out of training and selection.** No model was trained on them, and the fusion and its threshold were chosen by cross-validation on the training scans only.
- Two of the 23 training scans hold about half of the training lesions, and each network was trained with one random seed.

The scores and the outlines of every lesion are in `data/fusion/`.

### Liver network

We trained the liver network of the 20% training split again. It is a U-Net whose only input is a CT slice. It uses no clicked point and no labels when it runs.

Scores on 100 test scans (0-102 without 86, 88 and 90). **Dice is computed once for each whole scan, then averaged over the scans.** Every 5th slice was used.

| | Original U-Net | New U-Net |
|---|---|---|
| **Dice, whole scan** | 0.942 | **0.951** |
| Precision | 0.933 | 0.952 |
| Recall | 0.954 | 0.952 |
| Tumor area inside the outline | 91.5% | 91.2% |
| Scans with Dice below 0.90 | 9 | 6 |

- **The [recomputed scores](#recomputed-scores-of-the-original-runs) of the original network are lower** (Dice 0.807, or 0.906 with upright scans), because they are averages over slices, as in the original evaluation. Here each scan is scored as a whole.
- **Dice rises by 0.009** (95% interval +0.005 to +0.013), and 79 of the 100 scans improve.
- **The gain comes from fewer false areas,** for example on the spleen. Recall and the tumor area inside the outline did not improve.
- **Some scans still fail.** The worst is scan 94, which fell from 0.818 to 0.754.
- The tumor area is averaged over 91 scans. The other nine have no tumor in the slices used.
- The scores of every scan are in `data/website/`. The original network was scored in the same way, from a PyTorch copy that is not published.
- **Training:** scans 103-130 for 30 epochs, with one random seed. The epoch was chosen on the validation scans 86 and 90.

### Website

<a id="website-december-2026"></a>

![Start page of the original website](../images/liver-home.jpg)

The source code of the original website (its start page is shown above) is lost. `website/` is a new, basic version with the same purpose. **It does not copy the original design.** The interface is in Traditional Chinese.

- Open a CT scan (`.nii` or `.nii.gz`) and move through the slices.
- Click a tumor to outline it on that slice, with the new fusion or with one of the three methods.
- Find tumors without a click, on one slice or in the whole scan.
- Undo, clear, and download the mask as a NIfTI file (the usual `.nii` format) that fits the opened scan.

**For research only, not for medical use.** It runs on your own computer, needs an NVIDIA GPU and accepts connections from that computer only.

```
pip install -r website/requirements.txt
python website/app.py --weights /path/to/website/weights
```

Use a separate Python environment, because the website needs other package versions than the scripts. If PyTorch reports an undefined symbol in a CUDA library, clear `LD_LIBRARY_PATH` first. Then open http://127.0.0.1:5000. The weights folder needs these four files:

| File | Network |
|---|---|
| `liver_unet_2to8_rebuild2026.pt` | the [new liver U-Net](#liver-network) |
| `yolov8m_seg_2to8_rebuild2026.pt`, `maskrcnn_2to8_rebuild2026.pt` | YOLOv8 and Mask R-CNN for one-click outlining |
| `yolov8m_seg_8to2_rebuild2026.pt` | YOLOv8 for automatic detection |

They are in the [2026 weights release](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026).

**Accuracy without labels.** All other tumor scores on this page use the liver outline of the dataset. The website has to find the liver itself, so we measured what that costs, on the same 92 test scans (9,298 lesions):

| Liver outline for the new fusion | Precision | Recall | F-measure |
|---|---|---|---|
| Found by the network, as on the website | 0.712 | 0.823 | 0.764 |
| From the labels | 0.734 | 0.840 | 0.783 |

- The liver network leaves out part of the tumors, so the website fills gaps in its outline. This was tuned on the validation scans 86 and 90.
- It refuses clicks far from the liver, which happened for 0.8% of the lesions. They count as 0 in the table.
- The click is still the center point from the labels. We have not tested clicks away from the center, and we have not measured the automatic detection with the liver network.

**To judge the website fairly,** use scans 0-102 without 86 and 90 for one-click outlining. For automatic detection, no LiTS17 scan is completely new to the website: YOLOv8 was trained on scans 0-102 and the liver network on scans 103-130. Use other scans for that.

**Orientation.** The website turns each scan with the information in its file header, which is wrong for some LiTS17 scans. The scores above were measured on correctly turned slices. If the spine is not at the bottom or the liver not on the left, use the flip buttons first.

**Automatic detection.** The website uses a YOLOv8 network that we trained again on scans 0-102, because the original weights are lost. With the liver outline from the labels, it reaches an F-measure of 0.582 on scans 103-130 (precision 0.496, recall 0.703). The original network reaches 0.617. False detections elsewhere are not counted in these scores. The training settings come from another surviving YOLOv8 run of the project, so they may differ from the original ones.

## Original results

### One click (report, figure 9)

Trained on about 20% of the scans, tested on 0-102.

The report calls this setting "semi-supervised", because the outlines need one click. All networks are trained on labeled scans.

| Method | Precision | Recall | F-measure | Status |
|---|---|---|---|---|
| **Original fusion rule** | **0.711** | **0.742** | **0.726** | cannot be checked, files lost; see the [rebuild](#scores-of-the-rebuild) |
| YOLOv8 | 0.52 | 0.54 | 0.53 | cannot be checked, files lost; see the [rebuild](#scores-of-the-rebuild) |
| U-Net | 0.463 | 0.650 | 0.540 | reproduced |
| ResUNet | 0.519 | 0.541 | 0.530 | reproduced |
| UNet++ | 0.485 | 0.420 | 0.450 | reproduced |
| SE-ResNet152 U-Net | 0.261 | 0.312 | 0.284 | reproduced, but wrong (see the corrected scores) |

These original scores contain evaluation errors, described [below](#errors-in-the-original-evaluation). With the original weights, the errors corrected and the 92 scans of the rebuild as test scans, they become:

| Method | Threshold | Precision | Recall | F-measure | Dice |
|---|---|---|---|---|---|
| U-Net | 0.1 | 0.488 | 0.671 | 0.565 | 0.515 |
| ResUNet | 0.5 | 0.540 | 0.541 | 0.540 | 0.505 |
| UNet++ | 0.5 | 0.500 | 0.420 | 0.457 | 0.428 |
| SE-ResNet152 U-Net (89 of the 92 scans) | 0.5 | 0.500 | 0.589 | 0.540 | 0.489 |

The thresholds are those of the report. With 0.1 instead of 0.5, UNet++ scores higher (see the [recomputed scores](#recomputed-scores-of-the-original-runs)). SE-ResNet152 U-Net is missing three scans, because its original evaluation stopped at scan 99.

### Fully automatic (report, figure 10)

Trained on about 80% of the scans, tested on 103-130.

| Method | Precision | Recall | F-measure | Status |
|---|---|---|---|---|
| **YOLOv8** | **0.570** | **0.673** | **0.617** | reproduced from saved predictions, not from weights |
| U-Net | 0.536 | 0.630 | 0.579 | reproduced |
| SE-ResNet152 U-Net | 0.539 | 0.596 | 0.566 | reproduced |
| ResUNet | 0.562 | 0.496 | 0.527 | reproduced |
| UNet++ | 0.528 | 0.413 | 0.464 | reproduced |

The slice offset, described [below](#errors-in-the-original-evaluation), lowered the scores of all these networks except SE-ResNet152 U-Net and YOLOv8. With this error corrected, and with the best of the thresholds that the original project tested (listed in `data/runs.json`), the original networks score:

| Method | Threshold | Precision | Recall | F-measure | Dice | YOLOv8 is ahead in F-measure by (95% interval) |
|---|---|---|---|---|---|---|
| **YOLOv8**, saved predictions | | **0.570** | **0.673** | **0.617** | **0.559** | |
| U-Net | 0.1 | 0.549 | 0.643 | 0.592 | 0.548 | +0.026 (+0.007 to +0.047) |
| ResUNet | 0.1 | 0.527 | 0.660 | 0.586 | 0.543 | +0.032 (+0.012 to +0.069) |
| SE-ResNet152 U-Net | 0.2 | 0.535 | 0.608 | 0.569 | 0.533 | +0.049 (+0.018 to +0.102) |
| SE-ResUNet | 0.2 | 0.502 | 0.580 | 0.538 | 0.498 | +0.080 (+0.052 to +0.121) |
| UNet++ | 0.1 | 0.507 | 0.534 | 0.520 | 0.491 | +0.098 (+0.059 to +0.164) |

SE-ResUNet is another original network that the report does not show. The table has the best of its three runs (`seresunet_8to2_e50_val`). Its weights are not published.

- **YOLOv8 is ahead of all five networks**, and none of the intervals includes 0. They come from resampling the 23 test scans.
- **The thresholds favor the other networks.** Each is the best of up to four tested values, chosen on the test scans, while YOLOv8 keeps its saved predictions.
- **YOLOv8 is also ahead when every scan has the same weight.** Scans 108 and 117 hold half of the 7,598 lesions, so we also averaged each scan first. All scores fall, but the ranking is nearly the same and the lead of YOLOv8 grows:

| Every scan has the same weight | F-measure | YOLOv8 is ahead by (95% interval) |
|---|---|---|
| **YOLOv8**, saved predictions | **0.535** | |
| U-Net | 0.497 | +0.039 (+0.013 to +0.069) |
| SE-ResNet152 U-Net | 0.469 | +0.066 (+0.037 to +0.096) |
| ResUNet | 0.464 | +0.071 (+0.029 to +0.128) |
| SE-ResUNet | 0.420 | +0.115 (+0.069 to +0.169) |
| UNet++ | 0.375 | +0.161 (+0.106 to +0.221) |

- **The score of SE-ResNet152 U-Net is optimistic,** because its [training was repeated](#recomputed-scores-of-the-original-runs) until the test score was high enough.
- **This holds for the original YOLOv8 only.** The network [trained again in 2026](#website) scores 0.582, below the corrected U-Net and ResUNet.

The scores of every lesion are in `data/automatic/`.

### Adaptive thresholding alone

Tested on 103-130.

The report gives no separate score for this method. These scores use another list of clicked points (`data/lesions_adaptive_test.csv`, 8,026 points instead of 7,598), so they are not directly comparable with the table above.

| Method | Precision | Recall | Dice |
|---|---|---|---|
| Original program | 0.724 | 0.742 | 0.629 |
| **[HU error](#errors-in-the-original-evaluation) corrected** | **0.693** | **0.786** | **0.650** |

### Errors in the original evaluation

By default the scripts repeat the original evaluation, including these errors. `evaluate.py --aligned` corrects the first two, `evaluate.py --upright` the third, and `evaluate_click.py --fixed` the last.

- **Slice offset.** For U-Net, ResUNet, UNet++ and SE-ResUNet, the tumor prediction came from the slice after the one the labels came from. For four of the five 8to2 runs in the [table of recomputed scores](#recomputed-scores-of-the-original-runs), this made the reported Dice 0.012 to 0.014 too low.
- **Orientation.** For `seresnet152_2to8`, the images of scans 0-52 and 68-82 were turned but their labels were not. With matching orientation the Dice is 0.4889, not 0.2573.
- **Upside-down scans.** In the 2to8 runs the networks were trained on upright scans, but scans 0-52 and 68-82 were tested as stored in LiTS17: upside down, and for 68-82 also mirrored. The effect on the tumor networks is small and goes both ways. On the liver networks it is large: with `--upright`, `liver_unet_2to8_e25` goes from Dice 0.807 to 0.906. The 8to2 runs are not affected.
- **HU overflow.** For adaptive thresholding, the HU values around the clicked point were stored as 8-bit integers, so 130 became -126 and the threshold came out too low. With the true values the Dice is 0.6498, not 0.6291.

**One more difference, not corrected.** For YOLOv8 on scans 103-130, the original script read the prediction one pixel away from the click, probably by mistake. `evaluate_click.py` repeats this to match the original scores, so all YOLOv8 scores for these scans include it. The effect is small: using the exact click lowers the F-measure of the original network by 0.001 and that of the network trained again by less than 0.001.

### Recomputed scores of the original runs

These are the original runs, scored again with our scripts. As in the original evaluation, the networks see only the liver area from the labels, and a prediction counts only if it is connected to the center point of the lesion.

The table shows the threshold with the best Dice of each run. The report used 0.1 for U-Net and 0.5 for the others.

| Run | Threshold | Reported Dice / precision / recall | Recomputed | `--aligned` (Dice) | `--aligned --upright` (Dice) |
|---|---|---|---|---|---|
| `seresnet152_8to2` | 0.2 | 0.5330 / 0.5350 / 0.6082 | 0.5330 / 0.5351 / 0.6081 | no change | no change |
| `unet_8to2_e100` | 0.1 | 0.5344 / 0.5362 / 0.6299 | 0.5344 / 0.5363 / 0.6299 | 0.5484 | no change |
| `resunet_8to2_e75` | 0.1 | 0.5307 / 0.5160 / 0.6467 | 0.5307 / 0.5160 / 0.6467 | 0.5434 | no change |
| `seresunet_8to2_e50_val` | 0.2 | 0.4856 / 0.4887 / 0.5715 | 0.4856 / 0.4888 / 0.5715 | 0.4982 | no change |
| `unetpp_8to2_e20` | 0.1 | 0.4787 / 0.4951 / 0.5268 | 0.4788 / 0.4951 / 0.5268 | 0.4909 | no change |
| `unet_2to8_e100` | 0.1 | 0.4909 / 0.4627 / 0.6496 | 0.4909 / 0.4628 / 0.6497 | 0.5101 | 0.5141 |
| `resunet_2to8_e100` | 0.5 | 0.4920 / 0.5190 / 0.5411 | 0.4920 / 0.5190 / 0.5412 (scan 90 left out, as in the original run) | 0.5109 | 0.5027 |
| `unetpp_2to8_e100` | 0.1 | 0.4592 / 0.4748 / 0.5172 | 0.4591 / 0.4748 / 0.5171 | 0.4739 | 0.4683 |
| `seresunet_2to8_e70` | 0.2 | 0.4534 / 0.4200 / 0.6653 | 0.4536 / 0.4202 / 0.6653 | 0.4747 | 0.4936 |
| `seresnet152_2to8` | 0.5 | 0.2573 / 0.2605 / 0.3119 | 0.2572 / 0.2603 / 0.3119 | 0.4889 | 0.4874 |
| `liver_unet_2to8_e25` | 0.5 | 0.8073 / 0.8269 / 0.8152 | 0.8073 / 0.8269 / 0.8152 | not affected | 0.9058 (`--upright` alone) |

`data/runs.json` holds the other runs and thresholds. One of them, `liver_seresunet_8to2_e25_window`, has `2to8` as its mode, because its original scores are for scans 0-102. Its weight file is named `8to2`, so it was probably tested on its own training scans.

Limits of the original training:

- The original training had no random seed. `train.py` follows the original settings, but a new model will not give exactly the same scores.
- The original SE-ResNet152 script repeated training until the score on the test scans was high enough, so its test score is optimistic.

### Lost files

These original files cannot be recovered. All of them now have a replacement made in 2026: the fusion program and its scores, the regression of adaptive thresholding, the YOLOv8 weights of both training splits, the Mask R-CNN weights of the 20% split, and the source code of the website.

Some original Mask R-CNN weights survive. Their training notebook used scans up to 113, which include all test scans of the 20% setting, so they were not used.

## Run the code

This part has the commands for all scores on this page, and a list of the files.

### Reproduce the scores

Run all commands in the main folder of the repository.

1. Install Python 3.10, 3.11 or 3.12 and run `pip install -r requirements.txt`. This is enough for steps 3 and 5.
2. Download the 131 [LiTS17 training scans](https://academictorrents.com/details/27772adef6f563a1ecc0ae19a528b956e6c803ce) (17 GB, about 50 GB unpacked; [official page](https://competitions.codalab.org/competitions/17094)) and put `volume-N.nii` and `segmentation-N.nii` in one folder.
3. Run adaptive thresholding or YOLOv8. They need no weights:

```
python evaluate_click.py --lits /path/to/LITS17 --method adaptive --fixed
python evaluate_click.py --lits /path/to/LITS17 --method yolo
```

   The YOLOv8 command gives the F-measure 0.618. The tables show 0.617, the value in the original project, which cuts precision and recall after three decimals. Without `--fixed`, adaptive thresholding repeats the [HU error](#errors-in-the-original-evaluation) of the original program.

4. The other networks need TensorFlow and trained weights. Use a separate environment with Python 3.10 or 3.11 and run `pip install -r requirements-unet.txt` there. Download the weights from the [Trained weights release](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-v1) into one folder. It holds the 8 networks of figures 9 and 10. The weights of the other runs in `data/runs.json` are not published.

```
python evaluate.py --lits /path/to/LITS17 --weights /path/to/weights --run unet_8to2_e100 --aligned
```

   At threshold 0.1 this gives the F-measure 0.592, as in the README. Without `--aligned` it repeats the slice offset of the original evaluation and gives 0.579, as in the report. `seresnet152_8to2` gives the same scores with and without it. For the one-click table, use the `2to8` runs with `--aligned --upright --skip 86 90`.

5. Score the rebuild and the new pixel-wise fusion (`pixel_fusion`) from their saved outlines. This needs no weights. Add `--cases 1` to try it on one scan:

```
python rebuild.py score --lits /path/to/LITS17
```

To repeat the predictions or the training, first run `pip install ultralytics==8.2.90 dill==0.4.1 torch==2.5.1 torchvision==0.20.1`. We used these versions; newer versions of PyTorch may not load the YOLOv8 weights. The rebuilt YOLOv8 weights do not load without `dill`. Then run the commands below. You can skip the two `train` commands if you use the [rebuilt weights](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026); the release page says where to put the files.

```
python rebuild.py prepare --lits /path/to/LITS17
python rebuild.py train
python rebuild.py predict
python rebuild_maskrcnn.py train
python rebuild_maskrcnn.py select
python rebuild_maskrcnn.py predict
python rebuild.py score --lits /path/to/LITS17
```

6. To repeat the new fusion, first do step 5, because it needs the prepared images and the weights of both networks. Then run the commands below. The five trainings took about five hours on one GPU.

```
pip install scikit-learn==1.7.2
for k in 0 1 2 3 4; do python crossval.py train --fold $k; python crossval.py export --fold $k; done
python crossval.py export
python fusion.py features --lits /path/to/LITS17
python fusion.py develop
python fusion.py features --lits /path/to/LITS17 --test
python fusion.py test --method boosting
```

   To make the saved outlines (`data/fusion/test_masks.zip`) again from the published classifier, run `python fusion.py masks` after the two `features` commands. The result is `results/crossval/test_masks.zip`. To score these outlines instead of the published ones, add `--pixel-fusion results/crossval/test_masks.zip` to the `rebuild.py score` command. The output names the file that was used.

7. To repeat the comparison with a standard Mask R-CNN, first do the `prepare` command of step 5. The training took about 45 minutes on one GPU. The scores are in the `maskrcnn` row.

```
python maskrcnn_standard.py train
python maskrcnn_standard.py select
python maskrcnn_standard.py predict
python rebuild.py score --lits /path/to/LITS17 --out results/standard/region
python rebuild.py score --lits /path/to/LITS17 --out results/standard/merge
```

8. To score the YOLOv8 network trained again for the fully automatic setting, run the first command. It needs no weights. To repeat the training, first do the `prepare` command of step 5, then run the other two. To skip the training, use the [rebuilt weights](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026).

```
python evaluate_click.py --lits /path/to/LITS17 --method yolo --labels data/rebuild/yolo_8to2_seed0.zip
python rebuild.py train --mode 8to2 --out results/yolo_8to2
python rebuild.py predict --mode 8to2 --out results/yolo_8to2
```

9. To train the liver network again, install `website/requirements.txt` and run the commands below. The result is `results/liver/liver_unet_2to8_2026.pt`; rename it to `liver_unet_2to8_rebuild2026.pt` for the website. To skip the training, use the [rebuilt weights](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026).

```
python train_liver.py prepare --lits /path/to/LITS17
python train_liver.py train
```

10. To score the website and its liver network, install `website/requirements.txt`, put the four [rebuilt weights](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026) into `website/weights` and run:

```
python evaluate_website.py tumors --lits /path/to/LITS17
python evaluate_website.py liver --lits /path/to/LITS17
```

### Files

| File | Purpose |
|---|---|
| `evaluate.py` | scores of one trained U-Net type network |
| `evaluate_click.py` | scores of adaptive thresholding and YOLOv8 |
| `train.py` | train one U-Net type network |
| `rebuild.py` | rebuild of adaptive thresholding, YOLOv8 and the fusion |
| `rebuild_maskrcnn.py` | rebuild of the click-anchored Mask R-CNN |
| `maskrcnn_standard.py` | standard Mask R-CNN, for comparison |
| `crossval.py` | YOLOv8 and Mask R-CNN predictions for training scans they have not seen |
| `fusion.py` | new pixel-wise fusion: features, comparison and test |
| `train_liver.py` | trains the liver network of the website |
| `evaluate_website.py` | scores of the website and its liver network |
| `website/` | website: `app.py` (pages and files), `engine.py` (networks) |
| `models.py`, `lits.py` | networks; data loading, preprocessing and metrics |
| `data/lesions_test.csv`, `data/lesions_train.csv` | lesion center points (the "click" of the doctor), made from the LiTS17 labels. **The names follow the 80% split:** `lesions_train.csv` holds scans 0-102, which are the test scans of the one-click methods, and `lesions_test.csv` holds scans 103-130 |
| `data/lesions_adaptive_test.csv` | the points used for adaptive thresholding |
| `data/yolo_8to2_labels.zip` | YOLOv8 predictions for scans 103-130 |
| `data/rebuild/` | regression, merging rule and predictions of the rebuild; `yolo_8to2_seed0.zip` is for scans 103-130 |
| `data/automatic/` | scores of the six original networks (errors corrected, thresholds as in the README) and of the YOLOv8 trained again (`yolo_retrained`) for every lesion of scans 103-130. The original YOLOv8 gives 0.618 here, for the reason in [step 3](#reproduce-the-scores) |
| `data/standard/` | scores of the click-anchored and the standard Mask R-CNN for every lesion |
| `data/fusion/` | scores of the new fusion and Mask R-CNN for every lesion, in the test and in cross-validation; `test_masks.zip` holds the outlines of the new fusion and `boosting.joblib` the trained classifier |
| `data/website/` | scores of the website for every lesion and of the liver network for every scan |
| `requirements.txt`, `requirements-unet.txt` | packages for scoring; packages for the U-Net type networks |
| `images/pipeline.png` | overview of the system; the CT images are drawings |
| `data/runs.json` | weight file, settings and reported scores of every run |
