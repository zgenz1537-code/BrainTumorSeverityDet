import glob
import os

import cv2
import numpy as np
import tqdm

from unext import IMG_SHAPE, UNeXt
from utils import CLASSES


def segment_cancer(path, mdl):
    img_ = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img_shape = img_.shape
    img_ = cv2.resize(img_, IMG_SHAPE[:-1])
    img_ = img_ / 255.0
    img_ = np.expand_dims(img_, axis=-1)
    img_ = np.array([img_], ndmin=2).astype(np.float32)
    pred = (mdl.predict(img_, verbose=False) > 0.2) * 1
    pred = pred[0]
    pred[pred > 0] = 255
    pred = pred.astype(np.uint8)
    pred = cv2.resize(pred, img_shape[::-1])
    return pred


if __name__ == "__main__":
    DATA_DIR = "Data/preprocessed"
    SAVE_DIR1 = "Data/segmented"
    SAVE_DIR2 = "Data/segment_drawn"
    SAVE_DIR3 = "Data/segment_mask"
    model = UNeXt()
    model.load_weights("models/unext/model.h5")
    for cls in CLASSES:
        images_list = sorted(glob.glob(os.path.join(DATA_DIR, cls, "*.jpg")))
        sp1 = os.path.join(SAVE_DIR1, cls)
        os.makedirs(sp1, exist_ok=True)
        sp2 = os.path.join(SAVE_DIR2, cls)
        os.makedirs(sp2, exist_ok=True)
        sp3 = os.path.join(SAVE_DIR3, cls)
        os.makedirs(sp3, exist_ok=True)

        for img_path in tqdm.tqdm(
            images_list,
            desc="[INFO] Segmenting Tumor Region From Class => {0} :".format(cls),
        ):
            im_name = os.path.basename(img_path)
            if os.path.isfile(os.path.join(sp1, im_name)):
                continue
            mask = segment_cancer(img_path, model)
            cv2.imwrite(os.path.join(sp3, im_name), mask)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            img = cv2.imread(img_path)
            annot = np.zeros_like(img)
            annot[mask == 255] = [0, 0, 255]
            overlay = cv2.addWeighted(img, 0.8, annot, 0.5, 0)
            if len(contours):
                for i, contour in enumerate(contours):
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), 2)
                segmented = cv2.bitwise_and(img, img, mask=mask)
                cv2.imwrite(os.path.join(sp1, im_name), segmented)
                cv2.imwrite(os.path.join(sp2, im_name), overlay)
