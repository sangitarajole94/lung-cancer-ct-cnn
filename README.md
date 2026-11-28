# Lung Cancer CT Image Classification using CNN

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify lung CT scan images from the **IQ-OTH/NCCD** dataset into three categories: **Benign cases**, **Malignant cases**, and **Normal cases**.

## Dataset
- **Source:** IQ-OTH/NCCD Lung Cancer Dataset (1,097 CT scan images across 3 classes).
- Place the extracted folder `The IQ-OTHNCCD lung cancer dataset` in the project root directory before running.

## Project Structure
- `check_data.py` — Validates dataset folders, class counts, and image readability.
- `preprocess.py` — Resizes images (`128x128`), normalizes pixel values (`0–1`), performs a stratified train/val/test split, and augments training images.
- `model.py` — Defines the 3-block CNN architecture (`Conv2D`, `MaxPooling2D`, `Dropout`, `Dense`, `Softmax`).
- `train.py` — Trains the CNN with `ModelCheckpoint` and `EarlyStopping` and saves `outputs/best_cnn_model.keras` and `outputs/training_curves.png`.
- `evaluate.py` — Evaluates the best model on the test set and generates `outputs/confusion_matrix.png` and `outputs/sample_predictions.png`.

## How to Run
```bash
pip install -r requirements.txt
py -3.11 check_data.py
py -3.11 train.py
py -3.11 evaluate.py
