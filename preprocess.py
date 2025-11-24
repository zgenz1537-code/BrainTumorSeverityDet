import glob
import os

import cv2
import numpy as np
import tqdm

from utils import CLASSES


def wiener_filter(img):
    dft = np.fft.fft2(img)
    pspec = (np.abs(dft)) ** 2
    noise = 5
    wiener = pspec / (pspec + noise)
    wiener = wiener * dft
    restored = np.fft.ifft2(wiener)
    restored = np.real(restored)
    restored = restored.clip(0, 255).astype(np.uint8)
    return restored


def contrast_enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab_planes = list(cv2.split(lab))
    clahe_ = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(5, 5))
    lab_planes[0] = clahe_.apply(lab_planes[0])
    lab = cv2.merge(lab_planes)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


if __name__ == "__main__":
    data_dir = "Data/data"
    save_dir = "Data/preprocessed"
    for c in CLASSES:
        files = glob.glob(f"{data_dir}/images/{c}/*.jpg")
        for f in tqdm.tqdm(
            files, desc="[INFO] PreProcessing Images From Class :: {0}".format(c)
        ):
            sf = f"{save_dir}/{c}/{os.path.basename(f)}"
            os.makedirs(os.path.dirname(sf), exist_ok=True)
            img = cv2.imread(f)
            wf = wiener_filter(img)
            ce = contrast_enhance(wf)
            img = cv2.cvtColor(ce, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(sf, img)
