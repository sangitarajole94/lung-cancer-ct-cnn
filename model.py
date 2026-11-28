import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn(input_shape=(128, 128, 3), num_classes=3, learning_rate=1e-3):
  model = models.Sequential([
      layers.Input(shape=input_shape),
      # Block 1: Convolution + ReLU + Max Pooling
      layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
      layers.MaxPooling2D((2, 2)),
      # Block 2: Convolution + ReLU + Max Pooling
      layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
      layers.MaxPooling2D((2, 2)),
      # Block 3: Convolution + ReLU + Max Pooling
      layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
      layers.MaxPooling2D((2, 2)),
      # Dropout to reduce overfitting
      layers.Dropout(0.3),
      # Fully Connected Layer + Softmax output for 3 classes
      layers.Flatten(),
      layers.Dense(128, activation="relu"),
      layers.Dropout(0.4),
      layers.Dense(num_classes, activation="softmax"),
  ])

  model.compile(
      optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
      loss="sparse_categorical_crossentropy",
      metrics=["accuracy"],
  )
  return model


if __name__ == "__main__":
  cnn = build_cnn()
  cnn.summary()