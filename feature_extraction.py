if True:
    from reset_random import reset_random

reset_random()
import glob
import os
import time

import cv2
import numpy as np
import tqdm
from keras.applications.imagenet_utils import preprocess_input
from keras_preprocessing.image import img_to_array, load_img
from keras_cv_attention_models.hornet import HorNetSmall
from keras.models import Model
import cmapy
from utils import CLASSES

SHAPE = (224, 224, 3)


def get_hornet_small_model():
    print("[INFO] Building HorNetSmall Model")
    model = HorNetSmall(input_shape=SHAPE)
    model = Model(inputs=model.input, outputs=model.layers[523].output)
    return model


def get_image_to_predict(im_path):
    img = load_img(im_path, target_size=SHAPE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)


def get_feature(img, model):
    feature = model.predict(img, verbose=False)[0]
    feature = feature.mean(axis=(0, 1)).flatten()
    return feature.tolist()


if __name__ == "__main__":
    DATA_DIR = "Data/segmented"
    SAVE_DIR = "Data/features"
    m = get_hornet_small_model()
    for cls in CLASSES:
        sd = os.path.join(SAVE_DIR, cls)
        os.makedirs(sd, exist_ok=True)
        images_list = sorted(glob.glob(os.path.join(DATA_DIR, cls, "*")))
        for img_path in tqdm.tqdm(
            images_list,
            desc="[INFO] Extracting Features For Class :: {0}".format(cls),
        ):
            im_name = os.path.basename(img_path)
            im_save_path = os.path.join(sd, im_name)
            im = get_image_to_predict(img_path)
            fe = get_feature(im, m)
            fm = cv2.imread(img_path)
            fm = cv2.applyColorMap(fm, cmapy.cmap("hot"))
            cv2.imwrite(im_save_path, fm)
            image = cv2.imread(img_path)
            im_name = im_name.replace(".jpg", ".npy")
            np.save(f"{sd}/{im_name}", fe)
        time.sleep(0.1)
