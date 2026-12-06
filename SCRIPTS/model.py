"""
STARTER CODE: train and evaluate a rock/paper/scissors classifier.

Run from the project root (the folder that contains DATA/ and SCRIPTS/):
    python3 SCRIPTS/model.py

What is already done for you:
  - loading the images and the person-based train / val / test split
  - evaluation: accuracy, per-gesture recall, majority baseline, speed, confusion matrix

What YOU need to write (search for "TODO"):
  1. build_model()  - a pretrained CNN with a new 3-class output layer
  2. train()        - compile and fit the model
  3. main()         - your training plan (e.g. train the new layer, then fine-tune)

Outputs (saved to OUTPUT/):
  OUTPUT/rps_model.keras          your trained model (the optional live game loads this)
  OUTPUT/classification_report.csv
  OUTPUT/confusion_matrix.png
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

PROJECT_ROOT = Path(".")  # must be run from the project root
DATA_DIR = PROJECT_ROOT / "DATA"
OUTPUT_DIR = PROJECT_ROOT / "OUTPUT"
MANIFEST_PATH = DATA_DIR / "rps_manifest.csv"
MODEL_PATH = OUTPUT_DIR / "rps_model.keras"

LABELS = ["rock", "paper", "scissors"]
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

# Success criteria from the rubric (fractions between 0 and 1)
GOAL_ACCURACY = 0.80
GOAL_RECALL = 0.70


####################################### loading images / data splits (provided) #######################################
def load_images(paths):
    """Read images into one (N, 224, 224, 3) array with pixel values 0-255."""
    images = np.zeros((len(paths), IMG_SIZE, IMG_SIZE, 3), dtype="uint8")
    for i, path in enumerate(paths):
        images[i] = tf.keras.utils.img_to_array(tf.keras.utils.load_img(path))
    return images


def load_split(manifest, split):
    """Return the image paths and integer labels (0=rock, 1=paper, 2=scissors) for one split."""
    rows = manifest[manifest["split"] == split]
    paths = [str(PROJECT_ROOT / p) for p in rows["path"]]
    labels = rows["label"].map(LABELS.index).to_numpy()
    return paths, labels


####################################### modeling (YOUR WORK) #######################################
def build_model():
    """Return a Keras model that takes (224, 224, 3) images with pixel values 0-255
    and outputs 3 class probabilities (rock, paper, scissors).

    TODO: Suggested approach (transfer learning, see SUPPLEMENTAL/):
      - Load a pretrained CNN from tf.keras.applications (e.g. MobileNetV2) with
        include_top=False and weights="imagenet", and freeze it at first.
      - Scale pixels to the range that network expects (MobileNetV2 expects -1 to 1).
      - Optionally add data augmentation layers (flip, rotation, zoom, brightness).
      - Pool the features and add a Dense(3, activation="softmax") output layer.
    Return the model. (To fine-tune later, you can keep a reference to the
    pretrained base, e.g. as a global or by returning it too and updating main().)
    """
    raise NotImplementedError("TODO: build your model in build_model()")


def train(model, x_train, y_train, x_val, y_val, learning_rate, max_epochs):
    """Compile and fit the model on the training set, using the validation set to monitor it.

    TODO:
      - model.compile(...) with an optimizer, a loss for one-hot labels, and an accuracy metric
      - model.fit(...) on (x_train, y_train) with validation_data=(x_val, y_val)
      - Consider tf.keras.callbacks.EarlyStopping on validation loss.
    Never pass the test set here.
    """
    raise NotImplementedError("TODO: write the training step in train()")


####################################### evaluation (provided) #######################################
def time_per_image(model, x_test, n=100):
    """Average milliseconds to classify one image (matters for the live game)."""
    n = min(n, len(x_test))
    for i in range(min(5, n)):  # warm-up
        model(x_test[i:i + 1], training=False)
    start = time.perf_counter()
    for i in range(n):
        model(x_test[i:i + 1], training=False)
    return (time.perf_counter() - start) / n * 1000


def evaluate_model(model, x_test, test_labels):
    """Print and save test accuracy, per-gesture recall, baseline, and speed."""
    predicted = model.predict(x_test, batch_size=BATCH_SIZE).argmax(axis=1)
    report = classification_report(test_labels, predicted, target_names=LABELS, output_dict=True)
    print("\n" + classification_report(test_labels, predicted, target_names=LABELS))
    pd.DataFrame(report).T.to_csv(OUTPUT_DIR / "classification_report.csv")

    majority = pd.Series(test_labels).value_counts(normalize=True)
    print(f"Majority-class baseline: {majority.max():.3f} (always predict {LABELS[majority.idxmax()]})")
    print(f"Time per image: {time_per_image(model, x_test):.1f} ms")

    accuracy = report["accuracy"]
    recalls = {label: report[label]["recall"] for label in LABELS}
    print(f"\nTest accuracy: {accuracy:.3f}  (goal >= {GOAL_ACCURACY:.0%}: {accuracy >= GOAL_ACCURACY})")
    print("Recall: " + ", ".join(f"{k}: {v:.3f}" for k, v in recalls.items()))
    print(f"Every gesture recall >= {GOAL_RECALL:.0%}: {all(r >= GOAL_RECALL for r in recalls.values())}")
    return predicted


def plot_confusion_matrix(test_labels, predicted):
    matrix = confusion_matrix(test_labels, predicted)
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(cmap="Blues")
    plt.title("Confusion matrix (test set)")
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()


####################################### main #######################################
def main():
    tf.keras.utils.set_random_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    train_paths, train_labels = load_split(manifest, "train")
    val_paths, val_labels = load_split(manifest, "val")
    test_paths, test_labels = load_split(manifest, "test")
    print(f"Images - train: {len(train_paths)}, val: {len(val_paths)}, test: {len(test_paths)}")
    # Expected: Images - train: 3177, val: 694, test: 629

    x_train, x_val, x_test = load_images(train_paths), load_images(val_paths), load_images(test_paths)
    y_train = tf.keras.utils.to_categorical(train_labels, len(LABELS))
    y_val = tf.keras.utils.to_categorical(val_labels, len(LABELS))

    # TODO: your training plan. For example:
    #   Stage 1 - build the model and train only the new output layer (learning rate ~1e-3)
    #   Stage 2 - (optional) unfreeze the top layers of the pretrained CNN and
    #             fine-tune with a much lower learning rate (~1e-5)
    # Make every choice (learning rate, epochs, layers) using the VALIDATION set only.
    model = build_model()
    train(model, x_train, y_train, x_val, y_val, learning_rate=1e-3, max_epochs=10)

    model.save(MODEL_PATH)

    # Use the test set ONCE, after all modeling decisions are final.
    predicted = evaluate_model(model, x_test, test_labels)
    plot_confusion_matrix(test_labels, predicted)


if __name__ == "__main__":
    main()
