import os

import numpy as np
import pandas as pd
import prettytable
import tensorflow as tf
from keras import backend as K
from keras.callbacks import Callback
from keras.layers import Conv2D, Dropout
from keras.losses import binary_crossentropy
from keras.regularizers import l2
from matplotlib import pyplot as plt

from performance_evaluator.metrics import evaluate
from performance_evaluator.plots import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

plt.rcParams["font.family"] = "Space Mono"
CLASSES = ["Meningioma", "Glioma", "Pituitary"]


smooth = 1.0
dropout_rate = 0.5
act = "relu"


def dice_loss(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = y_true_f * y_pred_f
    score = (2.0 * K.sum(intersection) + smooth) / (
        K.sum(y_true_f) + K.sum(y_pred_f) + smooth
    )
    return 1.0 - score


def bce_dice_loss(y_true, y_pred):
    return binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)


def get_iou_vector(A, B):
    t = A > 0
    p = B > 0
    intersection = np.logical_and(t, p)
    union = np.logical_or(t, p)
    iou = (np.sum(intersection) + 1e-10) / (np.sum(union) + 1e-10)
    return iou


def iou_metric(label, pred):
    return tf.compat.v1.py_func(get_iou_vector, [label, pred > 0.5], tf.float64)


def standard_unit(input_tensor, stage, nb_filter, kernel_size=3):
    x = Conv2D(
        nb_filter,
        (kernel_size, kernel_size),
        activation=act,
        name="conv" + stage + "_1",
        kernel_initializer="he_normal",
        padding="same",
        kernel_regularizer=l2(1e-4),
    )(input_tensor)
    x = Dropout(dropout_rate, name="dp" + stage + "_1")(x)
    x = Conv2D(
        nb_filter,
        (kernel_size, kernel_size),
        activation=act,
        name="conv" + stage + "_2",
        kernel_initializer="he_normal",
        padding="same",
        kernel_regularizer=l2(1e-4),
    )(x)
    x = Dropout(dropout_rate, name="dp" + stage + "_2")(x)

    return x


class TrainingCallbackSeg(Callback):
    def __init__(self, measures_csv_path, model_dir):
        self.measures_csv_path = measures_csv_path
        self.model_dir = model_dir
        if os.path.isfile(self.measures_csv_path):
            self.df = pd.read_csv(self.measures_csv_path)
        else:
            self.df = pd.DataFrame(
                [],
                columns=[
                    "epoch",
                    "accuracy",
                    "val_accuracy",
                    "loss",
                    "val_loss",
                    "iou_metric",
                    "val_iou_metric",
                ],
            )
            self.df.to_csv(self.measures_csv_path, index=False)
        Callback.__init__(self)

    def on_epoch_end(self, epoch, logs=None):
        self.df.loc[len(self.df.index)] = [
            str(int(epoch + 1)).zfill(2),
            round(logs["accuracy"], 4),
            round(logs["val_accuracy"], 4),
            round(logs["loss"], 4),
            round(logs["val_loss"], 4),
            round(logs["iou_metric"], 4),
            round(logs["val_iou_metric"], 4),
        ]
        self.df.to_csv(self.measures_csv_path, index=False)
        plot_measures(self.df, self.model_dir)


def plot_measures(df, sd):
    epochs = len(df)
    x = range(1, epochs + 1)
    acc = df["accuracy"].values
    val_acc = df["val_accuracy"].values
    loss = df["loss"].values
    val_loss = df["val_loss"].values
    iou_metric_ = df["iou_metric"].values
    val_iou_metric = df["val_iou_metric"].values
    data = {
        "Accuracy": [acc, val_acc],
        "Dice Loss": [loss, val_loss],
        "IOU Metric": [iou_metric_, val_iou_metric],
    }
    for k, v in data.items():
        fig = plt.figure(num=1)
        ax = fig.gca()
        ax.clear()
        ax.plot(x, v[0], label="Training")
        ax.plot(x, v[1], label="Testing")
        ax.set_ylabel("Value")
        ax.set_xlabel("Epoch")
        ax.set_title(k)
        ax.legend(loc="best")
        ax.grid(color="gray", linestyle="-", linewidth=0.5)
        fig.tight_layout()
        fig.savefig(os.path.join(sd, "{0}.png".format(k.replace(" ", ""))))


def print_df_to_table(df, p=True):
    field_names = list(df.columns)
    p_table = prettytable.PrettyTable(field_names=field_names)
    p_table.add_rows(df.values.tolist())
    d = "\n".join(
        ["\t\t{0}".format(p_) for p_ in p_table.get_string().splitlines(keepends=False)]
    )
    if p:
        print(d)
    return d


class TrainingCallback(Callback):
    def __init__(self, acc_loss_path, plt1, plt2):
        self.acc_loss_path = acc_loss_path
        self.plt1 = plt1
        self.plt2 = plt2
        if os.path.isfile(self.acc_loss_path):
            self.df = pd.read_csv(self.acc_loss_path)
            plot_acc_loss(
                self.df, self.plt1, self.plt2, os.path.dirname(self.acc_loss_path)
            )
        else:
            self.df = pd.DataFrame(
                [], columns=["epoch", "accuracy", "val_accuracy", "loss", "val_loss"]
            )
            self.df.to_csv(self.acc_loss_path, index=False)
        Callback.__init__(self)

    def on_epoch_end(self, epoch, logs=None):
        self.df.loc[len(self.df.index)] = [
            int(epoch + 1),
            round(logs["accuracy"], 4),
            round(logs["val_accuracy"], 4),
            round(logs["loss"], 4),
            round(logs["val_loss"], 4),
        ]
        self.df.to_csv(self.acc_loss_path, index=False)
        # print(
        #     "[EPOCH :: {0}] -> Acc :: {1} | Val_Acc :: {2} | Loss :: {3} | Val_Loss :: {4}".format(
        #         epoch + 1, *[format(v, ".4f") for v in self.df.values[-1][1:]]
        #     )
        # )
        plot_acc_loss(
            self.df, self.plt1, self.plt2, os.path.dirname(self.acc_loss_path)
        )


def plot_line(plt_, y1, y2, epochs, for_, save_path):
    ax = plt_.gca()
    ax.clear()
    ax.plot(range(epochs), y1, label="Training", color="dodgerblue")
    ax.plot(range(epochs), y2, label="Validation", color="orange")
    ax.set_title("Training and Validation {0}".format(for_))
    ax.set_xlabel("Epochs")
    ax.set_ylabel(for_)
    ax.set_xlim([0, epochs])
    ax.legend()
    plt_.tight_layout()
    plt_.savefig(save_path)


def plot_acc_loss(df, plt1, plt2, save_dir):
    epochs = len(df)
    acc = df["accuracy"].values
    val_acc = df["val_accuracy"].values
    loss = df["loss"].values
    val_loss = df["val_loss"].values
    plot_line(
        plt1, acc, val_acc, epochs, "Accuracy", os.path.join(save_dir, "accuracy.png")
    )
    plot_line(plt2, loss, val_loss, epochs, "Loss", os.path.join(save_dir, "loss.png"))


def plot(y, pred, prob, plts, results_dir):
    for_ = os.path.basename(results_dir).capitalize()
    print("[INFO] Evaluating {0} Data".format(for_))
    os.makedirs(results_dir, exist_ok=True)

    m = evaluate(y, pred, prob, CLASSES)
    df = m.overall_metrics
    df.to_csv(os.path.join(results_dir, "metrics.csv"), index=False)
    print_df_to_table(df)

    fig = plts[for_]["CONF_MAT"]
    ax = fig.gca()
    ax.clear()
    confusion_matrix(
        y,
        pred,
        CLASSES,
        ax=ax,
        title="{0} Confusion matrix".format(for_),
    )
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "conf_mat.png"))

    fig = plts[for_]["PR_CURVE"]
    ax = fig.gca()
    ax.clear()
    precision_recall_curve(
        y,
        prob,
        CLASSES,
        ax=ax,
        legend_ncol=1,
        title="{0} Precision-Recall Curve".format(for_),
    )
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "pr_curve.png"))

    fig = plts[for_]["ROC_CURVE"]
    ax = fig.gca()
    ax.clear()
    roc_curve(
        y,
        prob,
        CLASSES,
        ax=ax,
        legend_ncol=1,
        title="{0} ROC Curve".format(for_),
    )
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "roc_curve.png"))
