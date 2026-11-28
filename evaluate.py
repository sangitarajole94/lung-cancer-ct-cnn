from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from preprocess import CLASSES, load_and_prepare_data
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
  _, _, _, _, X_test, y_test = load_and_prepare_data(
      img_size=128, augment_train=True, seed=42
  )

  model_path = OUTPUT_DIR / "best_cnn_model.keras"
  model = tf.keras.models.load_model(str(model_path))

  y_probs = model.predict(X_test, verbose=0)
  y_pred = np.argmax(y_probs, axis=1)

  acc = accuracy_score(y_test, y_pred)
  print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
  print("Classification Report:")
  print(
      classification_report(
          y_test, y_pred, target_names=CLASSES, digits=4, zero_division=0
      )
  )

  cm = confusion_matrix(y_test, y_pred)
  print("Confusion Matrix:\n", cm)

  plt.figure(figsize=(7, 6))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap="Blues",
      xticklabels=CLASSES,
      yticklabels=CLASSES,
  )
  plt.title("Lung Cancer CT Classification - Confusion Matrix")
  plt.xlabel("Predicted Label")
  plt.ylabel("True Label")
  plt.tight_layout()
  cm_path = OUTPUT_DIR / "confusion_matrix.png"
  plt.savefig(cm_path, dpi=200)
  plt.close()

  # Save a 3x3 grid of sample test predictions
  plt.figure(figsize=(10, 10))
  num_samples = min(9, len(X_test))
  for i in range(num_samples):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_test[i])
    true_cls = CLASSES[y_test[i]]
    pred_cls = CLASSES[y_pred[i]]
    conf = y_probs[i][y_pred[i]] * 100
    color = "green" if y_test[i] == y_pred[i] else "red"
    plt.title(f"T: {true_cls}\nP: {pred_cls} ({conf:.1f}%)", color=color, fontsize=9)
    plt.axis("off")
  plt.tight_layout()
  sample_path = OUTPUT_DIR / "sample_predictions.png"
  plt.savefig(sample_path, dpi=200)
  plt.close()

  print(f"\nSaved confusion matrix to: {cm_path}")
  print(f"Saved sample predictions to: {sample_path}")


if __name__ == "__main__":
  main()