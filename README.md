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

The source code is not in this repository.
