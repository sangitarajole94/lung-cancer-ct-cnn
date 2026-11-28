from pathlib import Path
import matplotlib.pyplot as plt
from model import build_cnn
from preprocess import load_and_prepare_data
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def plot_curves(history, out_path: Path):
  acc = history.history.get("accuracy", [])
  val_acc = history.history.get("val_accuracy", [])
  loss = history.history.get("loss", [])
  val_loss = history.history.get("val_loss", [])
  epochs = range(1, len(acc) + 1)

  plt.figure(figsize=(12, 4))

  plt.subplot(1, 2, 1)
  plt.plot(epochs, acc, label="Train Accuracy")
  plt.plot(epochs, val_acc, label="Val Accuracy")
  plt.title("Accuracy over Epochs")
  plt.xlabel("Epoch")
  plt.ylabel("Accuracy")
  plt.legend()
  plt.grid(True, alpha=0.3)

  plt.subplot(1, 2, 2)
  plt.plot(epochs, loss, label="Train Loss")
  plt.plot(epochs, val_loss, label="Val Loss")
  plt.title("Loss over Epochs")
  plt.xlabel("Epoch")
  plt.ylabel("Loss")
  plt.legend()
  plt.grid(True, alpha=0.3)

  plt.tight_layout()
  plt.savefig(out_path, dpi=200)
  plt.close()


def main():
  X_train, y_train, X_val, y_val, _, _ = load_and_prepare_data(
      img_size=128, augment_train=True, seed=42
  )

  model = build_cnn(
      input_shape=X_train.shape[1:], num_classes=3, learning_rate=1e-3
  )

  model_path = OUTPUT_DIR / "best_cnn_model.keras"
  callbacks = [
      tf.keras.callbacks.ModelCheckpoint(
          filepath=str(model_path),
          monitor="val_accuracy",
          save_best_only=True,
          verbose=1,
      ),
      tf.keras.callbacks.EarlyStopping(
          monitor="val_loss",
          patience=5,
          restore_best_weights=True,
          verbose=1,
      ),
  ]

  history = model.fit(
      X_train,
      y_train,
      validation_data=(X_val, y_val),
      epochs=20,
      batch_size=32,
      callbacks=callbacks,
      verbose=1,
  )

  plot_curves(history, OUTPUT_DIR / "training_curves.png")
  print(f"\nTraining complete. Best model saved to: {model_path}")
  print(f"Curves saved to: {OUTPUT_DIR / 'training_curves.png'}")


if __name__ == "__main__":
  main()