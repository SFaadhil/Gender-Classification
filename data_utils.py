# src/data_utils.py
# ------------------------------------------------------------
# Dataset building + efficient HDF5 batch generator for training
# ------------------------------------------------------------

import os
import csv
import h5py
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import to_categorical


# -----------------------------
# 1) Build HDF5 from FairFace
# -----------------------------
def build_h5_dataset(
    train_csv: str,
    val_csv: str,
    image_dir: str,
    out_h5: str = "data/dataset.h5",
    img_size=(64, 64),
    num_classes: int = 3,
    overwrite: bool = False,
) -> str:
    """
    Reads FairFace CSVs + images and writes a compact HDF5 file with:
      X_train, y_train, X_val, y_val

    Args:
        train_csv: path to FairFace train_labels.csv
        val_csv: path to FairFace val_labels.csv
        image_dir: folder that contains 'train/' and 'val/' subfolders
        out_h5: output HDF5 path
        img_size: (W, H) resize for images sent to the CNN
        num_classes: number of classes (Male, Female, Other = 3)
        overwrite: if True, rebuild even if file exists

    Returns:
        The path to the generated HDF5 file.
    """
    os.makedirs(os.path.dirname(out_h5) or ".", exist_ok=True)

    if os.path.exists(out_h5) and not overwrite:
        print(f"[data_utils] {out_h5} already exists — skipping build.")
        return out_h5

    # Load CSVs
    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)

    # Ensure required columns exist
    for df, name in [(df_train, "train_labels.csv"), (df_val, "val_labels.csv")]:
        if "file" not in df.columns or "gender" not in df.columns:
            raise ValueError(
                f"[data_utils] CSV '{name}' must contain 'file' and 'gender' columns."
            )

    def _load_split(df: pd.DataFrame, split_name: str):
        X, y = [], []
        missing = 0
        for _, row in df.iterrows():
            rel = str(row["file"]).replace("\\", "/")  # normalize slashes
            img_path = os.path.join(image_dir, rel)
            img = cv2.imread(img_path)
            if img is None:
                missing += 1
                continue
            # BGR->RGB optional (CNN is robust either way; keep BGR for speed)
            img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
            img = img.astype("float32") / 255.0
            X.append(img)

            g = str(row["gender"])
            # Map genders to indices 0/1/2
            if g.lower().startswith("male"):
                y.append(0)
            elif g.lower().startswith("female"):
                y.append(1)
            else:
                y.append(2)

        if missing > 0:
            print(f"[data_utils] WARNING: {missing} {split_name} images could not be read and were skipped.")
        X = np.asarray(X, dtype=np.float32)
        y = to_categorical(y, num_classes=num_classes)
        return X, y

    print("[data_utils] Loading training split...")
    X_train, y_train = _load_split(df_train, "train")
    print("[data_utils] Loading validation split...")
    X_val, y_val = _load_split(df_val, "val")

    print(
        f"[data_utils] Saving HDF5 -> {out_h5}\n"
        f"  X_train: {X_train.shape}, y_train: {y_train.shape}\n"
        f"  X_val:   {X_val.shape},   y_val:   {y_val.shape}"
    )
    with h5py.File(out_h5, "w") as f:
        # compression keeps file small without hurting throughput
        f.create_dataset("X_train", data=X_train, compression="gzip", chunks=True)
        f.create_dataset("y_train", data=y_train, compression="gzip", chunks=True)
        f.create_dataset("X_val", data=X_val, compression="gzip", chunks=True)
        f.create_dataset("y_val", data=y_val, compression="gzip", chunks=True)

    return out_h5


# -------------------------------------
# 2) On-the-fly TensorFlow augmentation
# -------------------------------------
@tf.function
def _augment_batch_tf(batch_X: tf.Tensor) -> tf.Tensor:
    """Applies light augmentation; expects float32 in [0,1]."""
    batch_X = tf.image.random_flip_left_right(batch_X)
    batch_X = tf.image.random_brightness(batch_X, max_delta=0.2)
    batch_X = tf.image.random_contrast(batch_X, lower=0.8, upper=1.2)
    batch_X = tf.clip_by_value(batch_X, 0.0, 1.0)
    return batch_X


# ------------------------------------------------
# 3) High-throughput HDF5 generator (keeps file open)
# ------------------------------------------------
def data_generator(
    h5_path: str,
    x_key: str = "X_train",
    y_key: str = "y_train",
    batch_size: int = 32,
    augment: bool = False,
    shuffle: bool = True,
):
    """
    Yields batches indefinitely from an HDF5 dataset.
    The HDF5 file is kept open for the life of the generator (fast!).

    NOTE: Keras will iterate until 'steps_per_epoch' is reached.
    """
    f = h5py.File(h5_path, "r")  # keep open
    X = f[x_key]
    Y = f[y_key]
    n = X.shape[0]

    # index buffer reused every epoch
    idxs = np.arange(n)

    try:
        while True:
            if shuffle:
                np.random.shuffle(idxs)
            for start in range(0, n, batch_size):
                batch_idx = idxs[start : start + batch_size]
                sel = np.sort(batch_idx)
                batch_X = X[sel]
                batch_Y = Y[sel]

                if augment:
                    # Convert to tensor, augment, back to numpy
                    batch_X = tf.convert_to_tensor(batch_X, dtype=tf.float32)
                    batch_X = _augment_batch_tf(batch_X)
                    batch_X = batch_X.numpy()

                yield batch_X, batch_Y
    finally:
        # In case training exits early, make sure to close the file
        try:
            f.close()
        except Exception:
            pass


# ------------------------------------------------
# 4) Helpful utilities (optional)
# ------------------------------------------------
def inspect_h5(h5_path: str) -> dict:
    """Return a quick shape summary of an existing HDF5 dataset."""
    if not os.path.exists(h5_path):
        raise FileNotFoundError(h5_path)
    out = {}
    with h5py.File(h5_path, "r") as f:
        for k in ["X_train", "y_train", "X_val", "y_val"]:
            if k in f:
                out[k] = f[k].shape
    print(f"[data_utils] H5 summary for {h5_path}: {out}")
    return out


def quick_check_csvs(train_csv: str, val_csv: str, max_rows: int = 3):
    """Print a tiny preview of the CSVs to confirm columns/paths."""
    for path, name in [(train_csv, "train"), (val_csv, "val")]:
        if not os.path.exists(path):
            print(f"[data_utils] {name} CSV not found at: {path}")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            head = next(r, None)
            print(f"[data_utils] {name} header -> {head}")
            for i, row in enumerate(r):
                print(f"[data_utils] {name} row {i+1}: {row}")
                if i + 1 >= max_rows:
                    break
