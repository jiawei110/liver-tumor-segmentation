"""Train one of the networks from LiTS17 with the settings of the original scripts.

python train.py --lits /path/to/LITS17 --model unet --mode 8to2 --out unet_8to2.h5

The original runs had no random seed, so a new model scores close to the reported
numbers but not the same. evaluate.py with the original weights gives the exact numbers.
"""
import argparse

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K

import lits
from models import BUILDERS

# epochs, batch, share of the shuffled slices held out for validation, autoencoder pretraining
RECIPES = {
    "unet": (100, 10, 0.1, False),
    "resunet": (75, 9, 0.1, True),
    "unetpp": (20, 3, 0.0, False),
    "seresunet": (50, 4, 0.2, False),
    "seresnet152_unet": (70, 8, 0.0, False),
}


def dice_coef(y_true, y_pred):
    t, p = K.flatten(y_true), K.flatten(y_pred)
    return (2 * K.sum(t * p) + 1) / (K.sum(t * t) + K.sum(p * p) + 1)


def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def training_slices(root, case_list, jpg):
    """Tumour slices plus the same number of liver slices without tumour (tumour slices only for jpg)."""
    tumor, liver = [], []
    for case in case_list:
        volume, labels = lits.open_case(root, case)
        for z in range(volume.shape[2]):
            seg = lits.read_slice(labels, z)
            if not seg.any():
                continue
            if jpg:
                if (seg == 2).any():
                    mask = lits.original_orientation(seg == 2, case)[1::2, 1::2]
                    tumor.append((lits.jpg_crop(lits.read_slice(volume, z), seg, case, True), np.float32(mask)))
                continue
            small = np.uint8(cv2.resize(seg, (256, 256)))
            group = tumor if (small == 2).any() else liver
            if small.any():
                image = lits.liver_crop(lits.read_slice(volume, z), seg)
                group.append((np.float32(lits.original_orientation(image, case))[..., None],
                              np.float32(lits.original_orientation(small == 2, case))))
        print(f"case {case}: {len(tumor)} tumour slices", flush=True)
    chosen = tumor + liver[:len(tumor)]
    order = np.random.permutation(len(chosen))
    return np.stack([chosen[i][0] for i in order]), np.stack([chosen[i][1] for i in order])[..., None]


def pretrain_encoder(model, images, epochs):
    """Autoencoder on the same images; its encoder weights are copied into the network."""
    layers = tf.keras.layers
    n = next(i for i, l in enumerate(model.layers) if isinstance(l, layers.Conv2DTranspose))
    x = model.layers[n - 1].output
    for filters in (512, 256, 128, 64):
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same")(x)
            x = layers.LeakyReLU(alpha=0.2)(layers.BatchNormalization()(x))
    auto = tf.keras.Model(model.input, layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x))
    auto.compile(tf.keras.optimizers.Adam(1e-4), "mse")
    auto.fit(images, images, batch_size=8, epochs=epochs, verbose=2)  # layers are shared with `model`


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lits", required=True)
    ap.add_argument("--model", required=True, choices=sorted(RECIPES))
    ap.add_argument("--mode", default="8to2", choices=("8to2", "2to8"), help="8to2 trains on cases 0-102")
    ap.add_argument("--out", required=True, help="weight file to write (.h5)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--cases", type=int, nargs="*", help="only these training cases (for a quick check)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    epochs, batch, held_out, pretrain = RECIPES[args.model]
    epochs, batch = args.epochs or epochs, args.batch or batch
    jpg = args.model == "seresnet152_unet"
    case_list = args.cases or lits.cases("2to8" if args.mode == "8to2" else "8to2")
    x, y = training_slices(args.lits, case_list, jpg)
    held = int(len(x) * held_out)
    validation = (x[:held], y[:held]) if held else None
    x, y = x[held:], y[held:]

    if jpg:
        import segmentation_models as sm
        sm.set_framework("tf.keras")
        model = sm.Unet("seresnet152", classes=1, activation="sigmoid", input_shape=(256, 256, 3))
        rate = tf.keras.optimizers.schedules.ExponentialDecay(0.01, decay_steps=6000, decay_rate=0.5)
        model.compile(tf.keras.optimizers.SGD(rate, momentum=0.8), sm.losses.DiceLoss(), [sm.metrics.FScore()])
    else:
        model = BUILDERS[args.model]()
        if pretrain:
            pretrain_encoder(model, x, min(20, epochs))
        optimizer = tf.keras.optimizers.RMSprop if args.model == "seresunet" else tf.keras.optimizers.Adam
        model.compile(optimizer(1e-4), dice_loss, [dice_coef])
    stop = [tf.keras.callbacks.EarlyStopping("val_dice_coef", patience=10, mode="max")] if args.model == "seresunet" else []
    model.fit(x, y, batch_size=batch, epochs=epochs, validation_data=validation, callbacks=stop, verbose=2)
    model.save_weights(args.out)


if __name__ == "__main__":
    main()
