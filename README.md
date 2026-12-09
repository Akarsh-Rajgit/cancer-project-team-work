# Skin Cancer Detection — Benign vs. Malignant Lesion Classification with a CNN

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-F7931E?logo=scikitlearn&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-GPU-F9AB00?logo=googlecolab&logoColor=white)
![Task](https://img.shields.io/badge/Task-Binary%20Image%20Classification-blue)

A deep-learning project that classifies dermoscopic skin-lesion images as **benign** or **malignant** using a custom Convolutional Neural Network (CNN) built in TensorFlow/Keras. The repository covers the whole workflow: dataset indexing, data generators, model design, training, and evaluation with confusion-matrix and per-class metrics, followed by a critical analysis of the results and a concrete roadmap for improving them.

> **Disclaimer:** This is an educational / research project. It is **not** a medical device and must not be used for diagnosis or clinical decisions.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Results at a Glance](#results-at-a-glance)
3. [Dataset](#dataset)
4. [Pipeline](#pipeline)
5. [Model Architecture](#model-architecture)
6. [Training Configuration](#training-configuration)
7. [Evaluation](#evaluation)
8. [Analysis and Interpretation](#analysis-and-interpretation)
9. [Limitations and Roadmap](#limitations-and-roadmap)
10. [Getting Started](#getting-started)
11. [Repository Structure](#repository-structure)
12. [Tech Stack](#tech-stack)
13. [Author](#author)

---

## Problem Statement

Melanoma and other skin cancers are far more treatable when detected early, but visual screening depends on specialist availability and is subject to inter-observer variability. This project explores whether a CNN trained on labelled dermoscopy images can act as an automated first-pass classifier that separates **malignant** from **benign** lesions.

**Task type:** supervised binary image classification (2 classes, softmax output).

**Why recall on the malignant class matters:** in a screening setting a missed cancer (false negative) is much costlier than a false alarm (false positive). The evaluation below therefore reports sensitivity (malignant recall) explicitly, not only overall accuracy.

---

## Results at a Glance

Evaluated on the held-out test set of **660 images** after 50 epochs:

| Metric | Value |
|---|---|
| Test accuracy | **79.7 %** |
| Test loss | 0.648 |
| Sensitivity (malignant recall) | **86.7 %** (260 / 300) |
| Specificity (benign recall) | 73.9 % (266 / 360) |
| Malignant precision | 73.2 % |
| Benign precision | 86.9 % |
| Macro F1 | 0.80 |

Per-class report (class `0` = benign, class `1` = malignant; see the [label-order note](#label-order-note)):

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Benign (0) | 0.87 | 0.74 | 0.80 | 360 |
| Malignant (1) | 0.73 | 0.87 | 0.80 | 300 |
| **Accuracy** | | | **0.80** | 660 |
| Macro avg | 0.80 | 0.80 | 0.80 | 660 |
| Weighted avg | 0.81 | 0.80 | 0.80 | 660 |

The model is deliberately "cautious": it catches about 87 % of malignant lesions, at the price of flagging many benign lesions as malignant (94 false positives).

---

## Dataset

- **Source:** a Kaggle dermoscopy dataset of benign vs. malignant skin lesions (downloaded as `archive/`), organised in the standard class-per-folder layout.
- **Size:** 2,637 training images and 660 test images, RGB JPEGs, 2 classes.
- **Layout:**

```
archive/
├── train/
│   ├── benign/
│   └── malignant/
└── test/
    ├── benign/
    └── malignant/
```

- **Class order:** Keras assigns class indices alphabetically, so `benign = 0` and `malignant = 1`.

Sample training images show the realistic difficulty of the task: large variation in colour, lighting, hair occlusion, scale markers, lesion size and background skin tone, and benign and malignant lesions that are visually similar.

---

## Pipeline

```mermaid
flowchart LR
    A[Image folders<br/>train / test] --> B[Index files into<br/>pandas DataFrame<br/>filepath + label]
    B --> C[ImageDataGenerator<br/>flow_from_dataframe<br/>224x224 RGB, batch 32]
    C --> D[CNN<br/>4 conv blocks + dense head]
    D --> E[Adam, categorical<br/>cross-entropy, 50 epochs]
    E --> F[Evaluation<br/>accuracy, report,<br/>confusion matrix]
```

1. **Indexing:** the directory tree is walked with `os.listdir`, producing `train_df` and `test_df` (columns `filepaths`, `labels`). This makes the data inspectable and decouples the file layout from the generator.
2. **Loading:** `ImageDataGenerator.flow_from_dataframe` streams images from disk in batches of 32, resized to **224 x 224 x 3**, with one-hot labels (`class_mode='categorical'`). The training generator shuffles; the test generator does **not** (`shuffle=False`), which keeps predictions aligned with `test_gen.labels` for the confusion matrix.
3. **Modelling and training:** see below.
4. **Evaluation:** predictions are `argmax`-ed from the softmax output and compared against the ground truth with scikit-learn.

---

## Model Architecture

A sequential CNN with four convolution blocks that **narrow** in width (512 → 256 → 128 → 64 filters) followed by a small dense head. Every block uses the same pattern:

`Conv2D (3x3, ReLU) → BatchNormalization → MaxPooling2D (2x2) → Dropout (0.2)`

| # | Layer | Output shape | Params |
|---|---|---|---|
| 1 | Conv2D 512, 3x3 + BatchNorm | 222 x 222 x 512 | 14,336 + 2,048 |
| | MaxPool 2x2 + Dropout 0.2 | 111 x 111 x 512 | 0 |
| 2 | Conv2D 256, 3x3 + BatchNorm | 109 x 109 x 256 | 1,179,904 + 1,024 |
| | MaxPool 2x2 + Dropout 0.2 | 54 x 54 x 256 | 0 |
| 3 | Conv2D 128, 3x3 + BatchNorm | 52 x 52 x 128 | 295,040 + 512 |
| | MaxPool 2x2 + Dropout 0.2 | 26 x 26 x 128 | 0 |
| 4 | Conv2D 64, 3x3 + BatchNorm | 24 x 24 x 64 | 73,792 + 256 |
| | MaxPool 2x2 + Dropout 0.2 | 12 x 12 x 64 | 0 |
| | Flatten | 9,216 | 0 |
| 5 | Dense 32, ReLU + BatchNorm + Dropout 0.2 | 32 | 294,944 + 128 |
| 6 | Dense 2, softmax | 2 | 66 |

**Total: about 1.86 million parameters.** Almost all capacity sits in the second convolution (1.18 M) and the first dense layer (0.29 M).

Design rationale:

- **BatchNormalization** after each conv stabilises and speeds up training and reduces sensitivity to input scale.
- **Dropout (0.2)** after each block regularises a model that otherwise memorises a small dataset quickly.
- **Decreasing filter counts** concentrate computation on early, high-resolution feature maps and keep the flattened vector small (9,216), limiting dense-layer parameters.
- **Softmax over 2 units** with categorical cross-entropy (rather than a single sigmoid) keeps the code generalisable to more than two lesion classes.

---

## Training Configuration

| Setting | Value |
|---|---|
| Framework | TensorFlow / Keras 3 on Google Colab |
| Input | 224 x 224 x 3 |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Categorical cross-entropy |
| Batch size | 32 (set by the generator; the `batch_size` argument passed to `fit` is ignored for generators) |
| Epochs | 50 |
| Steps per epoch | 83 (2,637 / 32) |
| Throughput | about 70 s per epoch on the Colab GPU (the first epoch is slower while Drive files are cached) |
| Metrics tracked | accuracy and loss on train and validation |

### Learning curves

Training accuracy climbs from about 76 % to about 97 %, with training loss falling from 0.55 to roughly 0.07. Validation accuracy plateaus around **80 to 85 %** and is noisy (including sharp dips in the first 15 epochs), while validation loss stays well above training loss. See the [analysis](#analysis-and-interpretation).

> Add the exported accuracy and loss plots to `assets/` and embed them here: `![Accuracy](assets/accuracy_curve.png)` and `![Loss](assets/loss_curve.png)`.

---

## Evaluation

### Confusion matrix (test set, n = 660)

![Confusion matrix](assets/confusion_matrix.png)

The heatmap axes are labelled `Class 0` / `Class 1`; with the alphabetical mapping that is **benign / malignant**.

|  | Predicted benign | Predicted malignant |
|---|---|---|
| **Actual benign (360)** | 266 (true negatives) | 94 (false positives) |
| **Actual malignant (300)** | 40 (false negatives) | 260 (true positives) |

Derived metrics:

```
Accuracy    = (266 + 260) / 660        = 79.7 %
Sensitivity = 260 / (260 + 40)         = 86.7 %   (malignant recall)
Specificity = 266 / (266 + 94)         = 73.9 %
Precision   = 260 / (260 + 94)         = 73.4 %   (malignant)
NPV         = 266 / (266 + 40)         = 86.9 %
```

### Label-order note

`flow_from_dataframe` orders classes alphabetically (`benign = 0`, `malignant = 1`). Print `train_gen.class_indices` to confirm on your own run, and pass `target_names=['Benign', 'Malignant']` to `classification_report` in that order so the report is not mislabelled.

---

## Analysis and Interpretation

**Overfitting is the central issue.** The gap between ~97 % training accuracy and ~80 % test accuracy, together with a rising and noisy validation loss, shows the network memorises the 2.6 k training images rather than learning fully generalisable lesion features. A 1.86 M-parameter CNN trained from scratch on a small medical dataset is expected to behave this way.

**Unstable validation early on.** Validation accuracy collapsed to about 52 % at one epoch and to about 61 % at others, then recovered. This is characteristic of BatchNorm layers whose running statistics lag behind a high learning rate (0.001) combined with unnormalised input pixel values (see roadmap).

**Error profile favours safety.** The model trades specificity for sensitivity: 40 missed malignant lesions versus 94 false alarms. For a screening aid that is the preferable direction, but 74 % specificity would create a heavy follow-up burden in practice.

**Honest baseline.** About 80 % accuracy is a reasonable from-scratch baseline, and well below what transfer-learning approaches typically achieve on this kind of data. The value of this repository is the clean, reproducible pipeline and the diagnosed path to improvement.

---

## Limitations and Roadmap

Documented explicitly so the results are interpreted correctly.

**Current limitations**

- **No dedicated validation split.** The test set is passed as `validation_data` during training. No checkpointing or early stopping was applied (the final-epoch model is evaluated), so there is no model selection on the test set, but a proper train / validation / test split is still the correct protocol.
- **No input rescaling.** `ImageDataGenerator()` is created without `rescale=1/255`, so the network receives raw 0 to 255 pixel values.
- **No data augmentation.** No flips, rotations, zoom or colour jitter, which is the main lever against overfitting here.
- **Single run, no confidence intervals.** One seed, one split; results will vary between runs.
- **Subset-evaluation artefact.** An intermediate `model.evaluate(..., steps=test_steps)` call scored only the first 320 test images; because the test generator is unshuffled and ordered by folder, that subset is dominated by one class, so its 72.5 % figure should not be used. The full-test-set 79.7 % is the valid number.
- **Dataset scope.** Images come from one public benchmark; performance on other devices, populations and skin tones is unknown and likely worse.

**Planned improvements**

- [ ] Add `rescale=1./255` (or `preprocess_input` for the chosen backbone) to both generators.
- [ ] Add augmentation: horizontal / vertical flips, rotation, zoom, brightness and colour jitter.
- [ ] Create a stratified validation split; use `EarlyStopping`, `ModelCheckpoint` (monitor `val_loss`) and `ReduceLROnPlateau`.
- [ ] **Transfer learning** with ImageNet backbones (ResNet50, EfficientNet, MobileNetV2), freezing then fine-tuning.
- [ ] Report **ROC-AUC and precision-recall curves**, and tune the decision threshold to hit a target sensitivity.
- [ ] Use class weights or focal loss if class imbalance is confirmed.
- [ ] Add **Grad-CAM** heatmaps to verify the model attends to the lesion rather than rulers, hair or borders.
- [ ] Run k-fold cross-validation and multiple seeds; report mean ± standard deviation.
- [ ] Export the model (`.keras` / TFLite) and serve it via a small Flask or FastAPI app or Streamlit demo.

---

## Getting Started

### Prerequisites
- Python 3.10+ (developed on Python 3.12 in Google Colab)
- A GPU is strongly recommended (about 70 s per epoch on Colab; far slower on CPU)

### Installation

```bash
git clone https://github.com/<your-username>/skin-cancer-detection.git
cd skin-cancer-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
```

### Run

1. Download the dataset from Kaggle and extract it to `archive/` with the train / test folder layout shown above.
2. Open `skin_cancer_detection.ipynb` in Jupyter or Google Colab.
3. Update the paths (`train_data_dir`, `test_data_dir`). In Colab the notebook mounts Google Drive and reads from `drive/MyDrive/archive/...`.
4. Run all cells. Training takes roughly one hour on a Colab GPU for 50 epochs.

### Minimal inference snippet

```python
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

img = img_to_array(load_img("sample.jpg", target_size=(224, 224)))
probs = model.predict(img[np.newaxis, ...])[0]          # [P(benign), P(malignant)]
print({"benign": float(probs[0]), "malignant": float(probs[1])})
```

> Keep preprocessing identical to training. If you add `rescale=1/255` during training, apply the same scaling at inference.

---

## Repository Structure

```
skin-cancer-detection/
├── skin_cancer_detection.ipynb   # End-to-end notebook
├── assets/
│   ├── confusion_matrix.png
│   ├── accuracy_curve.png        # add
│   └── loss_curve.png            # add
├── requirements.txt              # add (see Installation)
├── .gitignore                    # exclude the dataset and saved models
└── README.md
```

Do not commit the dataset or large model files; link to the Kaggle source and use Git LFS or a release asset for weights.

---

## Tech Stack

- **Deep learning:** TensorFlow / Keras (Conv2D, BatchNormalization, MaxPooling2D, Dropout, Dense)
- **Data handling:** pandas, NumPy, `ImageDataGenerator.flow_from_dataframe`
- **Evaluation:** scikit-learn (`classification_report`, `confusion_matrix`)
- **Visualisation:** Matplotlib, Seaborn
- **Environment:** Google Colab with Google Drive storage

---

## Authors:
 Abhijeeth K V (abhijeethkv23cs@rnsit.ac.in),
 Aishwarya M C (aishwaryamc23cs@rnsit.ac.in),
 Akarsh Raj M Hulihalli (akarshrajmhulihalli23cs@rnsit.ac.in)
