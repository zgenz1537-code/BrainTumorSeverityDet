import glob
import os

import cv2
import numpy as np
import pandas as pd
import tqdm
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

from unext import IMG_SHAPE, UNeXt
from keras.optimizers.legacy import RMSprop
from utils import CLASSES, TrainingCallbackSeg, bce_dice_loss, iou_metric, plot_measures

plt.rcParams["font.family"] = "Space Mono"


def get_data():
    sp = os.path.join("Data/seg_data.npz")
    if not os.path.isfile(sp):
        IMAGES_DIR = "Data/preprocessed"
        MASKS_DIR = "Data/data/masks"
        x = []
        y = []
        for cls in CLASSES:
            images_list = glob.glob(os.path.join(IMAGES_DIR, cls, "*.jpg"))
            for img_path in tqdm.tqdm(
                images_list,
                desc="[INFO] Loading Images and Masks From Class => {0} :".format(cls),
            ):
                msk_name = os.path.basename(img_path).replace(".jpg", ".png")
                msk_path = os.path.join(MASKS_DIR, cls, msk_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
                mask[mask > 0] = 1
                img = cv2.resize(img, IMG_SHAPE[:-1])
                mask = cv2.resize(mask, IMG_SHAPE[:-1])
                x.append(img / 255.0)
                y.append(mask)
        x = np.expand_dims(np.array(x), axis=3)
        y = np.expand_dims(np.array(y), axis=3)
        np.savez(sp, x=x, y=y)
    else:
        print("[INFO] Loading Saved Data")
    return np.load(sp, allow_pickle=True)


if __name__ == "__main__":
    d = get_data()
    X = d["x"].astype(np.float32)
    Y = d["y"].astype(np.float32)

    train_x, test_x, train_y, test_y = train_test_split(X, Y, test_size=0.3)
    print("[INFO] Train Shape :: {0}".format(train_x.shape))
    print("[INFO] Test Shape :: {0}".format(test_x.shape))

    print("[INFO] Building UNeXt Model")
    model = UNeXt()
    print("[INFO] Compiling UNeXt With RMSProp Optimizer")
    model.compile(
        optimizer=RMSprop(learning_rate=0.001),
        loss=bce_dice_loss,
        metrics=["accuracy", iou_metric],
    )

    model_dir = "models/unext"
    os.makedirs(model_dir, exist_ok=True)
    measures_csv_path = os.path.join(model_dir, "measures.csv")
    model_path = os.path.join(model_dir, "model.h5")
    training_cb = TrainingCallbackSeg(measures_csv_path, model_dir)
    model_checkpoint = ModelCheckpoint(
        model_path,
        save_best_only=True,
        save_weights_only=True,
        monitor="val_loss",
        mode="min",
        verbose=0,
    )
    reduceLR = ReduceLROnPlateau(
        patience=4, verbose=2, monitor="val_loss", min_lr=1e-4, mode="min"
    )

    callback_list = [reduceLR, model_checkpoint, training_cb]

    initial_epoch = 0
    if os.path.isfile(model_path) and os.path.isfile(measures_csv_path):
        print("[INFO] Loading Pre-Trained Model :: {0}".format(model_path))
        model.load_weights(model_path)
        initial_epoch = len(pd.read_csv(measures_csv_path))

    print("[INFO] Fitting Data")
    model.fit(
        X,
        Y,
        batch_size=32,
        epochs=100,
        validation_data=(test_x, test_y),
        verbose=1,
        callbacks=callback_list,
        initial_epoch=initial_epoch,
    )
    plot_measures(training_cb.df, model_dir)
