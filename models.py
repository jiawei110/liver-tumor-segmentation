"""Network definitions. Layer order matches the trained .h5 weight files."""
from tensorflow.keras.layers import (Activation, Add, BatchNormalization, Concatenate, Conv2D,
                                     Conv2DTranspose, Dense, GlobalAveragePooling2D, Input, LeakyReLU,
                                     MaxPool2D, MaxPooling2D, Multiply, Reshape, UpSampling2D)
from tensorflow.keras.models import Model


def _conv_block(x, filters, bias=True):
    for _ in range(2):
        x = Conv2D(filters, 3, padding="same", use_bias=bias)(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)
    return x


def _res_conv_block(x, filters):
    x = shortcut = Conv2D(filters, 3, padding="same")(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = Add()([x, shortcut])
    x = BatchNormalization()(x)
    return LeakyReLU(alpha=0.2)(x)


def _up(x, skips, filters, bias=True, skips_first=False):
    x = Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    x = Concatenate()(skips + [x] if skips_first else [x] + skips)
    return _conv_block(x, filters, bias)


def _unet(shape, encoder_block):
    inputs = Input(shape)
    x, skips = inputs, []
    for filters in (64, 128, 256, 512):
        x = encoder_block(x, filters)
        skips.append(x)
        x = MaxPool2D(2)(x)
    x = _conv_block(x, 1024)
    for filters, skip in zip((512, 256, 128, 64), reversed(skips)):
        x = _up(x, [skip], filters)
    return Model(inputs, Conv2D(1, 1, padding="same", activation="sigmoid")(x))


def unet(shape=(256, 256, 1)):
    return _unet(shape, _conv_block)


def resunet(shape=(256, 256, 1)):
    return _unet(shape, _res_conv_block)


def unetpp(shape=(256, 256, 1)):
    inputs = Input(shape)
    f = (64, 128, 256, 512)
    n, x = {}, inputs
    for i in range(4):
        n[i, 0] = _conv_block(x, f[i], bias=False)
        x = MaxPool2D(2)(n[i, 0])
    n[4, 0] = _conv_block(x, 1024, bias=False)
    for i, j in ((0, 1), (1, 1), (0, 2), (2, 1), (1, 2), (0, 3), (3, 1), (2, 2), (1, 3), (0, 4)):
        n[i, j] = _up(n[i + 1, j - 1], [n[i, k] for k in range(j)], f[i], bias=False, skips_first=True)
    return Model(inputs, Conv2D(1, 1, padding="same", activation="sigmoid")(n[0, 4]))


def _squeeze_excite(x, ratio=8):
    filters = x.shape[-1]
    s = Reshape((1, 1, filters))(GlobalAveragePooling2D()(x))
    s = Dense(filters // ratio, activation="relu", kernel_initializer="he_normal", use_bias=False)(s)
    s = Dense(filters, activation="sigmoid", kernel_initializer="he_normal", use_bias=False)(s)
    return Multiply()([x, s])


def _bn_relu_conv(x, filters, strides=1):
    return Conv2D(filters, 3, padding="same", strides=strides)(Activation("relu")(BatchNormalization()(x)))


def _shortcut(x, filters, strides=1):
    return BatchNormalization()(Conv2D(filters, 1, padding="same", strides=strides)(x))


def _se_res_block(x, filters, strides=1):
    y = _bn_relu_conv(_bn_relu_conv(x, filters, strides), filters)
    return _squeeze_excite(Add()([y, _shortcut(x, filters, strides)]))


def _aspp(x, filters):
    branches = [BatchNormalization()(Conv2D(filters, 3, dilation_rate=r, padding="same")(x)) for r in (6, 12, 18, 1)]
    return Conv2D(filters, 1, padding="same")(Add()(branches))


def _attention(g, x):
    filters = x.shape[-1]
    g = MaxPooling2D(2)(_bn_relu_conv(g, filters))
    return Multiply()([_bn_relu_conv(Add()([g, _bn_relu_conv(x, filters)]), filters), x])


def seresunet(shape=(256, 256, 1)):
    f = (32, 64, 128, 256, 512)
    inputs = Input(shape)
    y = Conv2D(f[0], 3, padding="same")(inputs)
    y = Activation("relu")(BatchNormalization()(y))
    y = Conv2D(f[0], 3, padding="same")(y)
    c1 = _squeeze_excite(Add()([y, _shortcut(inputs, f[0])]))
    c2 = _se_res_block(c1, f[1], 2)
    c3 = _se_res_block(c2, f[2], 2)
    c4 = _se_res_block(c3, f[3], 2)
    x = _aspp(c4, f[4])
    for skip, filters in ((c3, f[3]), (c2, f[2]), (c1, f[1])):
        x = UpSampling2D(2)(_attention(skip, x))
        x = _se_res_block(Concatenate()([x, skip]), filters)
    x = Conv2D(1, 1, padding="same")(_aspp(x, f[0]))
    return Model(inputs, Activation("sigmoid")(x))


def seresnet152_unet(shape=(256, 256, 3)):
    import os
    os.environ.setdefault("SM_FRAMEWORK", "tf.keras")
    import segmentation_models as sm
    return sm.Unet("seresnet152", classes=1, activation="sigmoid", input_shape=shape, encoder_weights=None)


BUILDERS = {"unet": unet, "resunet": resunet, "unetpp": unetpp, "seresunet": seresunet,
            "seresnet152_unet": seresnet152_unet}
