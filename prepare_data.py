import glob
import os

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tqdm

from utils import CLASSES


def prepare_data():
    DATA_DIR = "Data/source"
    SAVE_DIR = "Data/data"
    df_data = []
    files = glob.glob(os.path.join(DATA_DIR, "*.mat"))
    for file in tqdm.tqdm(files, desc="[INFO] Preparing Data :"):
        with h5py.File(file, "r") as f:
            f_name = "{0}".format(
                str(int(os.path.basename(file).split(".")[0])).zfill(4)
            )
            image = np.array(f["cjdata"]["image"])
            mask = np.array(f["cjdata"]["tumorMask"])
            mask = np.where(mask > 0, 255, 0)
            label = int(f["cjdata"]["label"][0][0] - 1)
            sd1 = os.path.join(SAVE_DIR, "images", CLASSES[label])
            os.makedirs(sd1, exist_ok=True)
            plt.imsave(os.path.join(sd1, f"{f_name}.jpg"), image, cmap="gray")
            sd2 = os.path.join(SAVE_DIR, "masks", CLASSES[label])
            os.makedirs(sd2, exist_ok=True)
            cv2.imwrite(os.path.join(sd2, f"{f_name}.png"), mask)
            pixel_spacing_mm = 1.0
            pixel_area_mm2 = pixel_spacing_mm**2
            binary_mask = (mask > 0).astype(np.uint8)
            tumor_area_pixels = np.sum(binary_mask)
            tumor_area_mm2 = tumor_area_pixels * pixel_area_mm2
            tumor_diameter_mm = round(2 * np.sqrt(tumor_area_mm2 / np.pi), 2)
            df_data.append(
                {
                    "image": f"{f_name}.jpg",
                    "mask": f"{f_name}.png",
                    "severity (diameter_mm)": tumor_diameter_mm,
                    "label_id": label,
                    "label": CLASSES[label],
                }
            )
    df = pd.DataFrame(df_data)
    df.to_csv(os.path.join(SAVE_DIR, "data.csv"), index=False)


if __name__ == "__main__":
    prepare_data()
