import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from unext import UNeXt
from train_unext import get_data
from utils import print_df_to_table


def precision_score(y_true, y_pred):
    intersect = np.sum(y_pred * y_true)
    total_pixel_pred = np.sum(y_pred)
    precision = np.mean(intersect / total_pixel_pred)
    return precision


def recall_score(y_true, y_pred):
    intersect = np.sum(y_pred * y_true)
    total_pixel_truth = np.sum(y_true)
    recall = np.mean(intersect / total_pixel_truth)
    return recall


def dice_score(y_true, y_pred):
    intersect = np.sum(y_pred * y_true)
    total_sum = np.sum(y_pred) + np.sum(y_true)
    f1 = np.mean(2 * intersect / total_sum)
    return f1


def jaccard_score(y_true, y_pred):
    intersect = np.sum(y_pred * y_true)
    union = np.sum(y_pred) + np.sum(y_true) - intersect
    iou = np.mean(intersect / union)
    return iou


def evaluate(y_true, y_pred):
    return [
        precision_score(y_true, y_pred),
        recall_score(y_true, y_pred),
        dice_score(y_true, y_pred),
        jaccard_score(y_true, y_pred),
    ]


if __name__ == "__main__":
    d = get_data()
    X = d["x"].astype(np.float32)
    Y = d["y"].astype(np.float32)

    train_x, test_x, train_y, test_y = train_test_split(X, Y, test_size=0.3)
    print("[INFO] Train Shape :: {0}".format(train_x.shape))
    print("[INFO] Test Shape :: {0}".format(test_x.shape))

    print("[INFO] Building UNeXt Model")
    model = UNeXt()
    model.load_weights("models/unext/model.h5")
    measures = []

    print("[INFO] Evaluating Train Data")
    train_y_pred = model.predict(train_x, batch_size=32)
    measures.append(evaluate(train_y, train_y_pred))

    print("[INFO] Evaluating Test Data")
    test_y_pred = model.predict(test_x, batch_size=32)
    measures.append(evaluate(test_y, test_y_pred))

    measures = np.array(measures).T
    df = pd.DataFrame(measures, columns=["Train", "Test"])
    df = df.round(4)
    df.insert(
        0,
        "Metrics",
        np.array(
            [
                "Precision",
                "Recall",
                "Dice",
                "Jaccard",
            ]
        ),
    )
    results_dir = "results/unext"
    os.makedirs(results_dir, exist_ok=True)
    df.to_csv(os.path.join(results_dir, "metrics.csv"), index=False)
    print_df_to_table(df)
