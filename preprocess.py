from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "The IQ-OTHNCCD lung cancer dataset"
if not DATASET_DIR.exists():
  DATASET_DIR = BASE_DIR

CLASSES = ["Bengin cases", "Malignant cases", "Normal cases"]
EXTS = {".png", ".jpg", ".jpeg"}
IMG_SIZE = 128


def augment_image(img: np.ndarray) -> list[np.ndarray]:
  """Generate light augmented variants for training images only."""
  aug_list = []

  # Horizontal flip
  aug_list.append(cv2.flip(img, 1))

  # Small rotations (-10 and +10 degrees)
  h, w = img.shape[:2]
  center = (w // 2, h // 2)
  for angle in (-10.0, 10.0):
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101
    )
    aug_list.append(rotated)

  return aug_list


def load_and_prepare_data(
    img_size: int = IMG_SIZE, augment_train: bool = True, seed: int = 42
):
  images = []
  labels = []

  for label_idx, cls in enumerate(CLASSES):
    cls_dir = DATASET_DIR / cls
    files = sorted([
        p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS
    ])
    for f in files:
      img_bgr = cv2.imread(str(f))
      if img_bgr is None:
        continue
      img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
      img_resized = cv2.resize(
          img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA
      )
      images.append(img_resized)
      labels.append(label_idx)

  X = np.array(images, dtype=np.uint8)
  y = np.array(labels, dtype=np.int64)

  # Split: 70% Train, 15% Val, 15% Test (stratified)
  X_train, X_temp, y_train, y_temp = train_test_split(
      X, y, test_size=0.30, random_state=seed, stratify=y
  )
  X_val, X_test, y_val, y_test = train_test_split(
      X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
  )

  # Augment training set only to avoid data leakage
  if augment_train:
    aug_X = [X_train]
    aug_y = [y_train]
    for img, lbl in zip(X_train, y_train):
      for aug_img in augment_image(img):
        aug_X.append(np.expand_dims(aug_img, axis=0))
        aug_y.append(np.array([lbl], dtype=np.int64))
    X_train = np.concatenate(aug_X, axis=0)
    y_train = np.concatenate(aug_y, axis=0)

  # Normalize pixel values to [0.0, 1.0]
  X_train = X_train.astype(np.float32) / 255.0
  X_val = X_val.astype(np.float32) / 255.0
  X_test = X_test.astype(np.float32) / 255.0

  return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
  X_tr, y_tr, X_va, y_va, X_te, y_te = load_and_prepare_data()
  print("X_train shape:", X_tr.shape, "y_train shape:", y_tr.shape)
  print("X_val shape  :", X_va.shape, "y_val shape  :", y_va.shape)
  print("X_test shape :", X_te.shape, "y_test shape :", y_te.shape)
  print("Pixel range  :", X_tr.min(), "to", X_tr.max())