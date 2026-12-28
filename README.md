# Liver Tumor Segmentation

A CT scan is a stack of X-ray images ("slices") through the body. Before a computer can learn to find liver tumors in them, people must outline the tumors in many scans by hand, slice by slice, which is slow. These hand-made examples are called training data.

This project aims to make that work faster. A doctor clicks a tumor once, and the system draws its outline on that slice. The project also includes a model that looks for tumors on its own, without a click. It is a graduation project by a team of four at the National University of Kaohsiung.

![Pipeline. One click: liver segmentation, then adaptive thresholding, click-anchored Mask R-CNN and YOLOv8 in parallel, then pixel-wise fusion. Fully automatic: liver segmentation, then YOLOv8](images/pipeline.png)

*How the system works. (a) After the click, the system finds the liver, three methods outline the tumor, and a fusion step combines their results pixel by pixel. (b) The fully automatic model needs no click. Dashed arrow: the outlines from (a) are planned as training data for the model in (b). The CT images are drawings, not patient data.*

[Demo video of the original system](https://youtu.be/Ki3aVb2vbBc) · [Project report (Chinese)](docs/project-report.pdf) · [Poster (Chinese)](images/poster.png) · [Full details](docs/details.md)

## Main contributions

The main score below is the **F-measure**. It goes from 0 to 1 and tells how well an outline matches the reference outline in the dataset (1 means identical).

- **Click-anchored Mask R-CNN (our improved version).** Mask R-CNN is a widely used neural network that finds and outlines objects in images. Our version searches only around the click. It combines the overlapping outlines it finds and trusts pixels near the click more. **F-measure 0.758**, against 0.618 for a standard Mask R-CNN, or 0.660 if that one also uses the click to pick and merge its outlines.
- **Adaptive thresholding.** Tumors are usually darker than the liver around them. Two simple formulas (regression models) use the brightness at the click to set a brightness cut-off for each tumor, and the connected darker area is the outline. **F-measure 0.710.**
- **Pixel-wise fusion (new in 2026).** A trained model combines three methods and decides for every pixel whether it is tumor: adaptive thresholding, the click-anchored Mask R-CNN and YOLOv8, a popular network that outlines objects in a whole image. **F-measure 0.783**, the best result with one click.
- **Fully automatic model.** YOLOv8 outlines tumors without a click. **F-measure 0.617**, the highest of the six original networks. The other five are U-Net, a common network for medical images, and variants of it. This model was tested on other scans, so its score is not comparable with the ones above.

### Original and new work

- **Original project, finished in December 2024:** the click-anchored Mask R-CNN, adaptive thresholding, the original fusion rule (it picks one method for each tumor) and the automatic YOLOv8.
- **Rebuilt in 2026:** some original files were lost, so we rebuilt the one-click methods from the report. For the Mask R-CNN, we had to [fill in or reinterpret some details](docs/details.md#what-the-report-does-not-say). The one-click scores below are for the rebuilt versions.
- **New in 2026:** the pixel-wise fusion and the current website.

## Results

All scores are on the public [LiTS17 dataset](https://arxiv.org/abs/1901.04056) of liver CT scans.

- **Lesion:** one tumor on one slice. A tumor that appears on 10 slices counts as 10 lesions and needs 10 clicks.
- **Precision:** how much of the outlined area is really tumor. **Recall:** how much of the tumor is inside the outline. Both are averaged over all lesions.
- **F-measure:** combines the average precision and recall into one score, 2PR / (P + R). 1 is perfect.
- **Dice:** the overlap with the true outline, computed for each lesion and then averaged. It is usually lower than the F-measure.

**No model was trained on the test scans.** The tests use the reference outlines of the dataset (the "labels") in three ways:

- **The clicks are simulated.** The program places each click at the center of the tumor.
- The liver outline also comes from the labels.
- The result is compared with the true tumor outline.

[How the scores are computed](docs/details.md#terms-and-data)

### One click (measured in 2026)

Trained on 23 scans, tested on 92 other scans (9,298 lesions). In plain words: with the best method, on average 73% of the outlined area is tumor, and 84% of the tumor is covered.

| Method | Precision | Recall | F-measure | Dice |
|---|---|---|---|---|
| **Pixel-wise fusion (new)** | **0.734** | **0.840** | **0.783** | **0.710** |
| Click-anchored Mask R-CNN | 0.753 | 0.763 | 0.758 | 0.681 |
| Original fusion rule, rebuilt | 0.713 | 0.749 | 0.730 | 0.642 |
| Adaptive thresholding | 0.658 | 0.770 | 0.710 | 0.599 |
| Standard Mask R-CNN, click also used to merge detections | 0.653 | 0.669 | 0.660 | 0.609 |
| Standard Mask R-CNN | 0.591 | 0.647 | 0.618 | 0.575 |
| U-Net | 0.488 | 0.671 | 0.565 | 0.515 |
| YOLOv8 | 0.443 | 0.557 | 0.493 | 0.464 |

U-Net, YOLOv8 and "Standard Mask R-CNN" do not see the click. For them, only the predicted region at the clicked point is scored.

- **The new fusion is 0.026 better than the click-anchored Mask R-CNN alone** (computed before rounding). When the test scans are resampled at random, the gain stays between 0.016 and 0.036 (95% confidence interval). The fusion was chosen on the training scans only. The lead is just as clear when every scan counts equally, however many lesions it has (0.780 against 0.747).
- **The click-anchored Mask R-CNN misses far fewer lesions: 0.2%, against 21.8% for the standard network,** or 16.1% if that one also uses the click. If outlines that are almost entirely wrong (Dice below 0.1) also count as missed, the shares are 3.5%, 23.7% and 18.4%.
- **The click helps most on small tumors.** For the smallest quarter of the lesions (up to 95 pixels), the click-anchored Mask R-CNN has an F-measure of 0.590, against 0.280 for the standard network, or 0.376 if that one also uses the click. [Full comparison](docs/details.md#click-anchored-and-standard-mask-r-cnn)

### Fully automatic (original networks)

Trained on about 80% of the scans, tested on 23 others (7,598 lesions). [Errors in the original evaluation](docs/details.md#errors-in-the-original-evaluation) are corrected.

The five networks other than YOLOv8 give every pixel a probability of being tumor, and a cut-off turns this into an outline. The original project tested several cut-offs. For each network we use the one that scores best on these test scans. **This gives them an advantage over YOLOv8.**

| Network | Precision | Recall | F-measure | Dice |
|---|---|---|---|---|
| **YOLOv8** | **0.570** | **0.673** | **0.617** | **0.559** |
| U-Net | 0.549 | 0.643 | 0.592 | 0.548 |
| ResUNet | 0.527 | 0.660 | 0.586 | 0.543 |
| SE-ResNet152 U-Net* | 0.535 | 0.608 | 0.569 | 0.533 |
| SE-ResUNet | 0.502 | 0.580 | 0.538 | 0.498 |
| UNet++ | 0.507 | 0.534 | 0.520 | 0.491 |

Scored in the same way as the one-click table: the predicted region at each labeled tumor, inside the labeled liver.

\* Its training was repeated until the test score was high enough, so this score is optimistic.

**YOLOv8 is ahead of all five other networks,** by 0.026 to 0.098. The lead over each of them stays above 0 in the 95% confidence interval, which comes from resampling the test scans. When every scan counts equally, the lead over the second-best network grows from 0.026 to 0.039. [Full comparison](docs/details.md#fully-automatic-report-figure-10)

## Try it

**Website.** A basic version, made in 2026, outlines a tumor with one click, looks for tumors automatically and saves the result. It finds the liver itself from the CT scan ([Dice 0.951 per scan](docs/details.md#liver-network)). It needs an NVIDIA GPU, its interface is in Chinese, and it is for research only. [How to run it](docs/details.md#website)

**Scores.** You can check the one-click scores of our methods, including the new fusion, from their saved outlines, without a GPU, TensorFlow or any training. You need Python 3.10 to 3.12.

1. Download the [LiTS17 training scans](https://academictorrents.com/details/27772adef6f563a1ecc0ae19a528b956e6c803ce) (a torrent, 17 GB, about 50 GB unpacked). For a first check, the two files of scan 1 are enough. The dataset is not part of this repository and has its own license (CC BY-NC-ND 4.0).
2. Unpack `volume-N.nii` and `segmentation-N.nii` into one folder.
3. Install four packages (about 400 MB) and score scan 1. This takes a few seconds:

```
pip install -r requirements.txt
python rebuild.py score --lits /path/to/LITS17 --cases 1
```

The output should look like this. Each row gives Dice, precision, recall and F-measure, in this order.

- `fusion` is the original fusion rule and `pixel_fusion` the new fusion.
- `adaptive_original_coefficients` uses the original regression. It was probably fitted on these test scans, so we do not report it.
- The last line counts which method the original fusion rule picked. For scan 1 it always picked adaptive thresholding, so the `fusion` and `adaptive` rows are the same.

```
38 lesions; dice, precision, recall, F of the averages
adaptive_original_coefficients: 0.6772 0.6667 0.8578 0.7503
adaptive: 0.6757 0.6684 0.8557 0.7506
yolo: 0.4538 0.3855 0.6736 0.4904
maskrcnn: 0.6766 0.6629 0.8487 0.7444
fusion: 0.6757 0.6684 0.8557 0.7506
pixel_fusion: 0.6951 0.6611 0.9040 0.7637
pixel_fusion outlines: data/fusion/test_masks.zip (published)
{'adaptive': 38}
```

Leave out `--cases 1` to score all 92 test scans, which takes a few minutes.

- Weights: [rebuilt in 2026](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-rebuild-2026) (YOLOv8, the click-anchored Mask R-CNN and the networks of the website) and [original](https://github.com/jiawei110/liver-tumor-segmentation/releases/tag/weights-v1) (U-Net family)
- [All steps to reproduce the scores](docs/details.md#reproduce-the-scores), including the new fusion
- [What each file does](docs/details.md#files)

## Limitations

- **The scores use help from the labels.** The click is the exact center of the tumor, and the liver outline is the true one. When the website finds the liver itself, the F-measure of the fusion is 0.764 instead of 0.783. Clicks away from the center were not tested.
- **Very small tumors remain difficult.** For 3.4% of the lesions, the outline of the fusion is almost entirely wrong (Dice below 0.1).
- **The original YOLOv8 weights are lost.** Its score of 0.617 comes from its saved predictions. The published replacement, trained again in 2026, scores 0.582, below U-Net and ResUNet.
- **We have not yet trained the automatic model on outlines made by this system,** although that is their purpose.
- **No doctor has tested the system,** and we have not measured how much time it saves.
- **One dataset and one training run per network.** We have not tested other hospitals or scanners, or how much the scores change between training runs.
