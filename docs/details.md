# Details

The full results, methods, limits and steps to reproduce them. For a short overview, see the [README](../README.md). New work comes first, the original results after it.

- [Terms and data](#terms-and-data)
- [New pixel-wise fusion (December 2026)](#new-pixel-wise-fusion-december-2026)
- [Click-anchored and standard Mask R-CNN (December 2026)](#click-anchored-and-standard-mask-r-cnn-december-2026)
- [Rebuild from the report (December 2026)](#rebuild-from-the-report-december-2026)
- [Liver network (December 2026)](#liver-network-december-2026)
- [Website (December 2026)](#website-december-2026)
- [Reproduce the scores](#reproduce-the-scores)
- [Files](#files)
- [Original results from the report](#original-results-from-the-report)
- [Errors in the original evaluation](#errors-in-the-original-evaluation)
- [Recomputed scores of the original runs](#recomputed-scores-of-the-original-runs)
- [Lost files](#lost-files)

## Terms and data

- **Case:** one CT scan of the public LiTS17 dataset (131 scans, numbered 0-130).
- **Lesion:** one tumor on one slice. A tumor that appears on 10 slices counts as 10 lesions.
- **HU:** the brightness unit of CT images.
- **Precision and recall:** the share of the predicted area that is tumor, and the share of the tumor that is found. Both are computed for each lesion and then averaged.
- **F-measure:** 2PR / (P + R) of the average precision and recall, as in the report.
- **Dice:** the overlap with the true outline, computed for each lesion and then averaged. It is lower than the F-measure, because the F-measure combines the two averages, so high precision on some lesions can make up for low precision on others. For the liver, Dice is computed once for each whole scan.
- **95% interval:** the range of a score difference when the test cases are resampled at random. It does not cover the variation between training runs.
- **"2to8" (20% training split):** trained on cases 103-130, tested on 0-102. Used for the one-click methods.
- **"8to2" (80% training split):** trained on cases 0-102, tested on 103-130. Used for the fully automatic networks.
- **"Reproduced":** we ran the evaluation again and got the reported value (within 0.001, or as closely as the report's chart can be read).

**What is scored.** Unless stated otherwise, the liver outline and the clicked point (the center of the lesion) come from the LiTS17 labels, as in the original evaluation. No network was trained on its test cases. Only the predicted region at a lesion marked in the labels counts. **False detections elsewhere are not counted,** also for the fully automatic networks.

In the result tables, the row with the best F-measure is bold. Differences are computed before rounding.

## New pixel-wise fusion (December 2026)

In the rebuild, the fusion rule of the report scores below our improved Mask R-CNN alone. We therefore designed a new fusion. **It is not part of the original project or its report.**

The rule of the report picks one of the three methods for each lesion. The new fusion decides for every pixel: a gradient boosting classifier reads the outputs of all three methods, the HU values and the distance to the click, and predicts whether the pixel is tumor.

Scores on the 92 test cases (9,298 lesions):

| Method | Precision | Recall | F-measure | F-measure minus improved Mask R-CNN (95% interval) |
|---|---|---|---|---|
| **Pixel-wise fusion (gradient boosting)** | **0.734** | **0.840** | **0.783** | **+0.026 (+0.016 to +0.036)** |
| Vote: pixels marked by at least two methods | 0.763 | 0.771 | 0.767 | +0.009 (+0.004 to +0.013) |
| Control: pick the best method for each lesion with a trained model | 0.727 | 0.791 | 0.758 | -0.000 (-0.005 to +0.006) |
| Improved Mask R-CNN (click-anchored) alone | 0.753 | 0.763 | 0.758 |  |
| Fusion rule of the report, rebuilt | 0.713 | 0.749 | 0.730 | -0.027 (-0.035 to -0.019) |

- **The new fusion beats the improved Mask R-CNN alone** in 74 of the 92 cases, and in all four lesion size groups. Its Dice is 0.710, against 0.681.
- **The gain comes from recall (+0.078).** Precision falls by 0.019, so the outlines include slightly more healthy tissue.
- **Combining pixels is what helps.** Picking one method for each lesion gives no gain, even with a trained model.

How it was chosen: YOLOv8 and Mask R-CNN were trained five more times, each time without one fifth of the 23 training cases, and the fusions were compared on the cases left out. The best one was fixed before any fusion of this section was scored on the test cases, and was then tested once.

| Cross-validation on the training cases | Precision | Recall | F-measure | F-measure minus improved Mask R-CNN (95% interval) |
|---|---|---|---|---|
| **Pixel-wise fusion, gradient boosting (chosen)** | **0.772** | **0.776** | **0.774** | **+0.023 (+0.007 to +0.040)** |
| Vote | 0.798 | 0.741 | 0.769 | +0.018 (+0.010 to +0.024) |
| Small U-Net | 0.778 | 0.750 | 0.764 | +0.013 (-0.017 to +0.039) |
| Logistic regression | 0.749 | 0.777 | 0.763 | +0.012 (-0.016 to +0.036) |
| Control: pick one method per lesion | 0.761 | 0.751 | 0.756 | +0.005 (-0.002 to +0.016) |
| Improved Mask R-CNN (click-anchored) alone | 0.767 | 0.735 | 0.751 |  |

What to keep in mind:

- **The comparison was corrected once.** In the first round the probability threshold came from a single fold, which made all trained pixel fusions score below Mask R-CNN (gradient boosting 0.685). We then took the threshold from all remaining folds together. This used training cases only.
- **The test cases were kept out of training and selection.** No model was trained on them, and the fusion and its threshold were chosen by cross-validation on the training cases only.
- Two of the 23 training cases hold about half of the training lesions, and each network was trained with one random seed.

The scores of every lesion are in `data/fusion/`.

## Click-anchored and standard Mask R-CNN (December 2026)

This shows what the click adds to Mask R-CNN. The standard network searches the whole slice and learns all of its lesions at once. Both networks use the same start weights, anchor sizes, learning rate, number of training steps (about 11,300) and training cases.

The standard network cannot use the click while it predicts, so the click is applied afterwards, in two ways:

- **Region at the click** (main comparison). The predicted region at the clicked point, as YOLOv8 and the U-Nets are scored.
- **Merged at the click.** Only detections that touch the click are kept. They are then merged like those of the click-anchored network.

Scores on the 92 test cases (9,298 lesions):

| Method | Precision | Recall | F-measure | Gain of the click-anchored network (95% interval) |
|---|---|---|---|---|
| **Improved Mask R-CNN (click-anchored)** | **0.753** | **0.763** | **0.758** | |
| Standard, region at the click | 0.591 | 0.647 | 0.618 | +0.140 (+0.106 to +0.180) |
| Standard, merged at the click | 0.653 | 0.669 | 0.660 | +0.098 (+0.068 to +0.132) |

The click-anchored network is better in 84 of the 92 cases, in both comparisons.

**The main reason is that fewer lesions are missed**, above all small ones. A lesion counts as missed if the prediction at the click does not overlap it at all. The standard network is scored by the region at the click:

| Lesion size (pixels) | Missed, standard | Missed, click-anchored | F-measure, standard | F-measure, click-anchored | Share of the Dice gain |
|---|---|---|---|---|---|
| 6-95 | 51.3% | 0.2% | 0.280 | 0.590 | 62% |
| 96-325 | 16.9% | 0.2% | 0.635 | 0.763 | 28% |
| 326-1,041 | 9.6% | 0.1% | 0.737 | 0.800 | 12% |
| 1,042-13,976 | 9.5% | 0.3% | 0.782 | 0.793 | -2% |
| All | 21.8% (2,028) | 0.2% (19) | 0.618 | 0.758 | 100% |

- **A stricter count of failures gives the same picture.** The click-anchored network always marks a 5 x 5 square at the click when it detects anything, which makes a complete miss unlikely. So we also count lesions with a very low Dice:

| Share of the lesions | Click-anchored | Standard, region at the click | Standard, merged at the click |
|---|---|---|---|
| Dice below 0.1 | 3.5% | 23.7% | 18.4% |
| Dice below 0.5 | 18.4% | 31.5% | 27.5% |

- **The lesions that the standard network misses account for 96% of the gain in average Dice.** On these 2,028 lesions the click-anchored network reaches an F-measure of 0.626.
- **On lesions that both networks find, the outlines are about equally good**: F-measure 0.790 for the standard and 0.795 for the click-anchored network.
- **Using the click only after detection is not enough.** It raises the F-measure of the standard network from 0.618 to 0.660, and 16.1% of the lesions are still missed. Using the click during training and detection raises it to 0.758.

What to keep in mind:

- The click-anchored network has the click as extra input. The comparison shows the value of that input for one-click outlining. It does not show that the network would be better at finding tumors without a click.
- The settings of both networks were chosen on the validation cases 86 and 90. For the region at the click, the lowest score threshold we tried (0.05) was the best one, so a lower one might do slightly better.
- Each network was trained once, with one random seed.

The scores of every lesion are in `data/standard/`.

## Rebuild from the report (December 2026)

The files behind the fusion result are lost, so we rebuilt that part from the description in the report. **These are new results, not the original ones.**

Trained on cases 103-130, validated on 86 and 90, tested on the other 92 cases of 0-102 (9,298 lesions):

| Method | Precision | Recall | F-measure | Dice | F-measure in the report |
|---|---|---|---|---|---|
| Fusion of the three methods | 0.713 | 0.749 | 0.730 | 0.642 | 0.726 |
| Adaptive thresholding | 0.658 | 0.770 | 0.710 | 0.599 | not given |
| YOLOv8 | 0.443 | 0.557 | 0.493 | 0.464 | 0.53 |
| **Improved Mask R-CNN (click-anchored)** | **0.753** | **0.763** | **0.758** | **0.681** | not given |
| U-Net, original weights, corrected | 0.488 | 0.671 | 0.565 | 0.515 | 0.54 |

- **The rebuilt fusion comes close to the report**, and it is well above YOLOv8 and U-Net, as the report says.
- **The improved Mask R-CNN alone (F-measure 0.758) is better than the rebuilt fusion**, by 0.027 in F-measure (95% interval 0.019 to 0.035, resampling cases). The report does not give a score for Mask R-CNN alone, so we cannot tell whether this was also true of the original. A [new fusion](#new-pixel-wise-fusion-december-2026) does better than both.
- **Fusion rule, from the report.** Start from adaptive thresholding. If its result is larger than 1,000 pixels, use YOLOv8. If YOLOv8 finds nothing at the clicked point, use Mask R-CNN. This picks adaptive thresholding for 6,257 lesions, YOLOv8 for 2,213 and Mask R-CNN for 828.

What the report does not say, and what we did:

- **Adaptive thresholding.** The regression was fitted again on cases 103-130, because the original coefficients appear to come from cases 0-102, which are the test cases here.
- **YOLOv8.** The settings and the two validation cases come from another surviving experiment of the project.
- **Improved Mask R-CNN:**
  - **Network:** rewritten in PyTorch, with a ResNet-50 that starts from public COCO weights.
  - **Boxes:** they start only from the 3 x 3 grid cells around the click, as in a surviving script of the project.
  - **Pixel score:** the report uses p = m * d, where m is the number of predictions that cover the pixel and d its distance to the click. Taken literally, this favors pixels far from the click. Here d falls from 1 at the click to 0 at the farthest predicted pixel.
  - **Chosen on the validation cases:** whether to use d, the threshold (a quarter of the predictions; the report gives none) and the overlap limit (0.99; the report removes boxes above 0.7).
- **Orientation.** LiTS17 stores cases 0-52 and 68-82 upside down compared with the training cases (68-82 also left to right), so they are turned before prediction. We found this after the first test. Before this correction the fusion scored 0.729 and Mask R-CNN 0.756. No other setting was changed after seeing the test scores.
- Each network was trained once, with one random seed.

## Liver network (December 2026)

We trained the liver network of the 20% training split again. It is a U-Net whose only input is a CT slice. It uses no clicked point and no labels when it runs.

Scores on 100 test patients (cases 0-102 without 86, 88 and 90). **Dice is computed once for each whole scan, then averaged over the patients.** Every 5th slice was used.

| | Original U-Net | New U-Net |
|---|---|---|
| **Dice, whole scan** | 0.942 | **0.951** |
| Precision | 0.933 | 0.952 |
| Recall | 0.954 | 0.952 |
| Tumor area inside the outline | 91.5% | 91.2% |
| Patients with Dice below 0.90 | 9 | 6 |

- **Dice rises by 0.009** (95% interval +0.005 to +0.013), and 79 of the 100 patients improve.
- **The gain comes from fewer false areas,** for example on the spleen. Recall and the tumor area inside the outline did not improve.
- **Some patients still fail.** The worst is case 94, which fell from 0.818 to 0.754.
- **Training:** cases 103-130 for 30 epochs, with one random seed. The epoch was chosen on the validation cases 86 and 90.

## Website (December 2026)

![Start page of the original website](../images/liver-home.jpg)

The source code of the original website (its start page is shown above) is lost. `website/` is a new, basic version with the same purpose. **It does not copy the original design.** The interface is in Traditional Chinese.

- Open a CT scan (`.nii` or `.nii.gz`) and move through the slices.
- Click a tumor to outline it on that slice, with the new fusion or with one of the three methods.
- Find tumors without a click, on one slice or in the whole scan.
- Undo, clear, and download the mask as a NIfTI file that fits the opened scan.

**For research only, not for medical use.** It runs on your own computer, needs an NVIDIA GPU and accepts connections from that computer only.

```
pip install -r website/requirements.txt
python website/app.py --weights /path/to/website/weights
```

Use a separate Python environment, because the website needs other package versions than the scripts. If PyTorch reports an undefined symbol in a CUDA library, clear `LD_LIBRARY_PATH` first. Then open http://127.0.0.1:5000. The weights folder needs these four files:

| File | Network |
|---|---|
| `liver_unet_2to8_rebuild2026.pt` | the [new liver U-Net](#liver-network-december-2026) |
| `yolov8m_seg_2to8_rebuild2026.pt`, `maskrcnn_2to8_rebuild2026.pt` | YOLOv8 and Mask R-CNN for one-click outlining |
| `yolov8m_seg_8to2_rebuild2026.pt` | YOLOv8 for automatic detection |

They are in the [2026 weights release](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026).

**Accuracy without labels.** All other tumor scores on this page use the liver outline of the dataset. The website has to find the liver itself, so we measured what that costs, on the same 92 test cases (9,298 lesions):

| Liver outline for the new fusion | Precision | Recall | F-measure |
|---|---|---|---|
| Found by the network, as on the website | 0.712 | 0.823 | 0.764 |
| From the labels | 0.734 | 0.840 | 0.783 |

- The liver network leaves out part of the tumors, so the website fills gaps in its outline. This was tuned on the validation cases 86 and 90.
- It refuses clicks far from the liver, which happened for 0.8% of the lesions. They count as 0 in the table.
- The click is still the center point from the labels. We have not tested clicks away from the center, and we have not measured the automatic detection with the liver network.

**Automatic detection.** The website uses a YOLOv8 network that we trained again on cases 0-102, because the original weights are lost. With the liver outline from the labels, it reaches an F-measure of 0.582 on cases 103-130 (precision 0.496, recall 0.703). The original network reaches 0.617. False detections elsewhere are not counted in these scores. The training settings come from another surviving YOLOv8 run of the project, so they may differ from the original ones.

## Reproduce the scores

Run all commands in the main folder of the repository.

1. Install Python 3.10, 3.11 or 3.12 and run `pip install -r requirements.txt`. This is enough for steps 3 and 5.
2. Download the 131 [LiTS17 training cases](https://academictorrents.com/details/27772adef6f563a1ecc0ae19a528b956e6c803ce) (17 GB, about 50 GB unpacked; [official page](https://competitions.codalab.org/competitions/17094)) and put `volume-N.nii` and `segmentation-N.nii` in one folder.
3. Run adaptive thresholding or YOLOv8. They need no weights:

```
python evaluate_click.py --lits /path/to/LITS17 --method adaptive
python evaluate_click.py --lits /path/to/LITS17 --method yolo
```

4. The other networks need TensorFlow and trained weights. Use a separate environment with Python 3.10 or 3.11 and run `pip install -r requirements-unet.txt` there. Download the weights from the [Trained weights release](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-v1) into one folder. It holds the 8 networks of figures 9 and 10. The weights of the other runs in `data/runs.json` are not published.

```
python evaluate.py --lits /path/to/LITS17 --weights /path/to/weights --run unet_8to2_e100
```

5. Score the rebuild. This needs no weights. Add `--cases 1` to try it on one case:

```
python rebuild.py score --lits /path/to/LITS17
```

To repeat the predictions or the training, first run `pip install ultralytics==8.2.90 dill==0.4.1`, which also installs PyTorch. The rebuilt YOLOv8 weights do not load without `dill`. Then run the commands below. You can skip the two `train` commands if you use the [rebuilt weights](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026); the release page says where to put the files.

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

## Files

| File | Purpose |
|---|---|
| `evaluate.py` | scores of one trained U-Net type network |
| `evaluate_click.py` | scores of adaptive thresholding and YOLOv8 |
| `train.py` | train one U-Net type network |
| `rebuild.py` | rebuild of adaptive thresholding, YOLOv8 and the fusion |
| `rebuild_maskrcnn.py` | rebuild of the improved (click-anchored) Mask R-CNN |
| `maskrcnn_standard.py` | standard Mask R-CNN, for comparison |
| `crossval.py` | YOLOv8 and Mask R-CNN predictions for training cases they have not seen |
| `fusion.py` | new pixel-wise fusion: features, comparison and test |
| `train_liver.py` | trains the liver network of the website |
| `website/` | website: `app.py` (pages and files), `engine.py` (networks) |
| `models.py`, `lits.py` | networks; data loading, preprocessing and metrics |
| `data/lesions_test.csv`, `data/lesions_train.csv` | lesion center points (the "click" of the doctor), made from the LiTS17 labels |
| `data/lesions_adaptive_test.csv` | the points used for adaptive thresholding |
| `data/yolo_8to2_labels.zip` | YOLOv8 predictions for cases 103-130 |
| `data/rebuild/` | regression, merging rule and predictions of the rebuild; `yolo_8to2_seed0.zip` is for cases 103-130 |
| `data/standard/` | scores of the click-anchored and the standard Mask R-CNN for every lesion |
| `data/fusion/` | scores of the new fusion and Mask R-CNN for every lesion, in the test and in cross-validation; `boosting.joblib` is the trained classifier |
| `requirements.txt`, `requirements-unet.txt` | packages for scoring; packages for the U-Net type networks |
| `images/pipeline.png` | overview of the system; the CT images are drawings |
| `data/runs.json` | weight file, settings and reported scores of every run |

## Original results from the report

### One click: train on about 20% of the cases, test on 0-102 (report, figure 9)

The report calls this setting "semi-supervised", because the outlines need one click. All networks are trained on labeled cases.

| Method | Precision | Recall | F-measure | Status |
|---|---|---|---|---|
| **Fusion of the three methods** | **0.711** | **0.742** | **0.726** | cannot be checked, files lost; see the [rebuild](#rebuild-from-the-report-december-2026) |
| YOLOv8 | 0.52 | 0.54 | 0.53 | cannot be checked, files lost; see the [rebuild](#rebuild-from-the-report-december-2026) |
| U-Net | 0.463 | 0.650 | 0.540 | reproduced |
| ResUNet | 0.519 | 0.541 | 0.530 | reproduced |
| UNet++ | 0.485 | 0.420 | 0.450 | reproduced |
| SE-ResNet152 U-Net | 0.261 | 0.312 | 0.284 | reproduced, but wrong (see the corrected scores) |

These original scores contain evaluation errors, described [below](#errors-in-the-original-evaluation). With the original weights, the errors corrected and the 92 cases of the rebuild as test cases, they become:

| Method | Precision | Recall | F-measure | Dice |
|---|---|---|---|---|
| U-Net | 0.488 | 0.671 | 0.565 | 0.515 |
| ResUNet | 0.540 | 0.541 | 0.540 | 0.505 |
| UNet++ | 0.500 | 0.420 | 0.457 | 0.428 |
| SE-ResNet152 U-Net (89 of the 92 cases) | 0.500 | 0.589 | 0.540 | 0.489 |

### Fully automatic setting: train on about 80% of the cases, test on 103-130 (report, figure 10)

| Method | Precision | Recall | F-measure | Status |
|---|---|---|---|---|
| **YOLOv8** | **0.570** | **0.673** | **0.617** | reproduced from saved predictions, not from weights |
| U-Net | 0.536 | 0.630 | 0.579 | reproduced |
| SE-ResNet152 U-Net | 0.539 | 0.596 | 0.566 | reproduced |
| ResUNet | 0.562 | 0.496 | 0.527 | reproduced |
| UNet++ | 0.528 | 0.413 | 0.464 | reproduced |

The slice offset, described [below](#errors-in-the-original-evaluation), lowered the scores of U-Net, ResUNet and UNet++. With this error corrected, and with the threshold that gives each network its best F-measure on these cases, the original networks score:

| Method | Threshold | Precision | Recall | F-measure | Dice | YOLOv8 is ahead in F-measure by (95% interval) |
|---|---|---|---|---|---|---|
| **YOLOv8**, saved predictions | | **0.570** | **0.673** | **0.617** | **0.559** | |
| U-Net | 0.1 | 0.549 | 0.643 | 0.592 | 0.548 | +0.026 (+0.007 to +0.047) |
| ResUNet | 0.1 | 0.527 | 0.660 | 0.586 | 0.543 | +0.032 (+0.012 to +0.069) |
| SE-ResNet152 U-Net | 0.2 | 0.535 | 0.608 | 0.569 | 0.533 | +0.049 (+0.018 to +0.102) |
| UNet++ | 0.1 | 0.507 | 0.534 | 0.520 | 0.491 | +0.098 (+0.059 to +0.164) |

- **YOLOv8 is ahead of all four networks**, and none of the intervals includes 0. They come from resampling the 23 test cases.
- **This holds for the original YOLOv8 only.** The network [trained again in 2026](#website-december-2026) scores 0.582, below the corrected U-Net and ResUNet.

### Adaptive thresholding alone (test on 103-130)

The report gives no separate score for this method. These scores use another list of clicked points (`data/lesions_adaptive_test.csv`, 8,026 points instead of 7,598), so they are not directly comparable with the table above.

| Method | Precision | Recall | Dice |
|---|---|---|---|
| Original program | 0.724 | 0.742 | 0.629 |
| **[HU error](#errors-in-the-original-evaluation) corrected** | **0.693** | **0.786** | **0.650** |

## Errors in the original evaluation

By default the scripts repeat the original evaluation, including these errors. `evaluate.py --aligned` corrects the first two, `evaluate.py --upright` the third, and `evaluate_click.py --fixed` the last.

- **Slice offset.** For U-Net, ResUNet, UNet++ and SE-ResUNet, the tumor prediction came from the slice after the one the ground truth came from. For four of the five 8to2 runs in the [table of recomputed scores](#recomputed-scores-of-the-original-runs), this made the reported Dice 0.012 to 0.014 too low.
- **Orientation.** For `seresnet152_2to8`, the images of cases 0-52 and 68-82 were turned but their ground truth was not. With matching orientation the Dice is 0.4889, not 0.2573.
- **Upside-down scans.** In the 2to8 runs the networks were trained on upright scans, but cases 0-52 and 68-82 were tested as stored in LiTS17: upside down, and for 68-82 also mirrored. The effect on the tumor networks is small and goes both ways. On the liver networks it is large: with `--upright`, `liver_unet_2to8_e25` goes from Dice 0.807 to 0.906. The 8to2 runs are not affected.
- **HU overflow.** For adaptive thresholding, the HU values around the clicked point were stored as 8-bit integers, so 130 became -126 and the threshold came out too low. With the true values the Dice is 0.6498, not 0.6291.

**One more difference, not corrected.** For YOLOv8 on cases 103-130, the original script looked one row away from the clicked point. `evaluate_click.py` repeats this, and all YOLOv8 scores for these cases include it. The effect is small: looking exactly at the click lowers the F-measure of the original network by 0.001 and that of the network trained again by less than 0.001.

## Recomputed scores of the original runs

The input is cropped with the ground-truth liver, and a prediction counts only if it is connected to the lesion's center point.

The table shows the threshold with the best Dice of each run. The report used 0.1 for U-Net and 0.5 for the others.

| Run | Threshold | Reported Dice / precision / recall | Recomputed | `--aligned` (Dice) | `--aligned --upright` (Dice) |
|---|---|---|---|---|---|
| `seresnet152_8to2` | 0.2 | 0.5330 / 0.5350 / 0.6082 | 0.5330 / 0.5351 / 0.6081 | same input | same input |
| `unet_8to2_e100` | 0.1 | 0.5344 / 0.5362 / 0.6299 | 0.5344 / 0.5363 / 0.6299 | 0.5484 | same input |
| `resunet_8to2_e75` | 0.1 | 0.5307 / 0.5160 / 0.6467 | 0.5307 / 0.5160 / 0.6467 | 0.5434 | same input |
| `seresunet_8to2_e50_val` | 0.2 | 0.4856 / 0.4887 / 0.5715 | 0.4856 / 0.4888 / 0.5715 | 0.4982 | same input |
| `unetpp_8to2_e20` | 0.1 | 0.4787 / 0.4951 / 0.5268 | 0.4788 / 0.4951 / 0.5268 | 0.4909 | same input |
| `unet_2to8_e100` | 0.1 | 0.4909 / 0.4627 / 0.6496 | 0.4909 / 0.4628 / 0.6497 | 0.5101 | 0.5141 |
| `resunet_2to8_e100` | 0.5 | 0.4920 / 0.5190 / 0.5411 | 0.4920 / 0.5190 / 0.5412 (case 90 left out, as in the original run) | 0.5109 | 0.5027 |
| `unetpp_2to8_e100` | 0.1 | 0.4592 / 0.4748 / 0.5172 | 0.4591 / 0.4748 / 0.5171 | 0.4739 | 0.4683 |
| `seresunet_2to8_e70` | 0.2 | 0.4534 / 0.4200 / 0.6653 | 0.4536 / 0.4202 / 0.6653 | 0.4747 | 0.4936 |
| `seresnet152_2to8` | 0.5 | 0.2573 / 0.2605 / 0.3119 | 0.2572 / 0.2603 / 0.3119 | 0.4889 | 0.4874 |
| `liver_unet_2to8_e25` | 0.5 | 0.8073 / 0.8269 / 0.8152 | 0.8073 / 0.8269 / 0.8152 | not affected | 0.9058 (`--upright` alone) |

`data/runs.json` holds the other runs and thresholds.

Limits of the original training:

- The original training had no random seed. `train.py` follows the original settings, but a new model will not give exactly the same scores.
- The original SE-ResNet152 script repeated training until the score on the test cases was high enough, so its test score is optimistic.

## Lost files

These original files cannot be recovered. All of them now have a replacement made in 2026: the fusion program and its scores, the regression of adaptive thresholding, the YOLOv8 weights of both training splits, the Mask R-CNN weights of the 20% split, and the source code of the website.

Some original Mask R-CNN weights survive. Their training notebook used cases up to 113, which include all test cases of the 20% setting, so they were not used.
