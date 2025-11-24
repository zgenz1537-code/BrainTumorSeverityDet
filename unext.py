from keras.layers import (
    Activation,
    Add,
    Conv2D,
    Dense,
    Input,
    LayerNormalization,
    Reshape,
    DepthwiseConv2D,
    MaxPooling2D,
    UpSampling2D,
    Concatenate,
)
from keras.models import Model

IMG_SHAPE = (128, 128, 1)


def MLP_Block(tokens, hidden_units):
    x = LayerNormalization()(tokens)
    x = Dense(hidden_units)(x)
    x = Activation("gelu")(x)
    x = Dense(int(tokens.shape[-1]))(x)
    return Add()([tokens, x])


def UNeXt_Block(x, filters):
    x1 = DepthwiseConv2D(3, padding="same")(x)
    x1 = Conv2D(filters, 1, padding="same")(x1)

    h, w, c = x1.shape[1], x1.shape[2], x1.shape[3]
    tokens = Reshape((h * w, c))(x1)
    tokens = MLP_Block(tokens, max(64, c * 2))
    x2 = Reshape((h, w, c))(tokens)

    return Activation("relu")(Add()([x1, x2]))


def UNeXt():
    inputs = Input(shape=IMG_SHAPE)

    e1 = UNeXt_Block(inputs, 32)
    p1 = MaxPooling2D()(e1)

    e2 = UNeXt_Block(p1, 64)
    p2 = MaxPooling2D()(e2)

    e3 = UNeXt_Block(p2, 128)
    p3 = MaxPooling2D()(e3)

    e4 = UNeXt_Block(p3, 256)

    d3 = UpSampling2D()(e4)
    d3 = UNeXt_Block(Concatenate()([d3, e3]), 128)

    d2 = UpSampling2D()(d3)
    d2 = UNeXt_Block(Concatenate()([d2, e2]), 64)

    d1 = UpSampling2D()(d2)
    d1 = UNeXt_Block(Concatenate()([d1, e1]), 32)

    outputs = Conv2D(1, 1, activation="sigmoid")(d1)

    return Model(inputs, outputs)
