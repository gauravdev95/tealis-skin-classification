# TrustSkin AI 🩺

### A Trustworthy Skin Lesion Classification System with Calibration, Uncertainty, Explainability and Domain Generalization

---

## 📑 Table of Contents

- [1. Abstract](#-1-abstract)
- [2. Introduction](#-2-introduction)
- [3. Literature Survey](#-3-literature-survey)
- [4. Problem Statement](#-4-problem-statement)
- [5. Methodology](#-5-methodology)
- [6. Requirement (Hardware / Software / Other)](#-6-requirement-hardware--software--other)
- [7. Conclusion and Future Work](#-7-conclusion-and-future-work)
- [8. References](#-8-references)
- [9. Appendices](#-9-appendices)
- [Project Structure](#-project-structure)
- [Installation](#️-installation)
- [Usage](#-usage)
- [Current Implementation Status](#-current-implementation-status)

> 🩺 **This document follows the project synopsis.** TRUSTSKIN AI is a *research and educational* project — a clinical **decision-support tool** that assists, and never replaces, a clinician. Its output is a **recommendation for review**, not a medical diagnosis.

---

## 📖 1. Abstract

Skin lesion classifiers are accurate on the data they were trained on, but their real usefulness in clinics is limited. A model may be overconfident, may silently fail on unseen or unclear images, and gives no way for a doctor to check its reasoning. **TrustSkin AI** is a single, practical system that combines an accurate classifier with:

- **Calibration** — honest confidence via Temperature Scaling
- **Uncertainty** — an explicit signal via Monte Carlo Dropout
- **Explainability** — visual verification via Grad-CAM++
- **Domain generalization** — a test on a dataset it has never seen (external PH2)

The three trust signals are combined into a **Trust Indicator** with a **predict-or-reject rule**, giving the model an honest *"I don't know"* option so it can decline rather than guess on unclear images. The complete system is evaluated both on its own test partition and on the external PH2 dataset to check whether it truly generalises.

---

## 📚 2. Introduction

### 2.1 Background

Skin cancer, and in particular melanoma, must be detected early because early treatment dramatically improves survival. A melanoma found early has a five-year survival rate above 99%, whereas the same lesion found late drops to around 30%. Doctors usually examine skin lesions through a **dermatoscope**, a magnifying device that reveals the surface patterns of a mole. Reading these images correctly is a specialist skill, and it directly decides whether a patient is treated in time.

Concern about accuracy is therefore not optional. A model that is highly accurate on the data it was trained on, but fails on data from a different hospital or device, is not helpful in real clinics.

### 2.2 How classification models work today

Modern systems treat skin lesion classification as an image classification problem. A convolutional neural network is trained on many labelled dermoscopic images and learns to map each image to one of several lesion classes. On the training population these models reach high accuracy. Their weakness is that they easily memorise the specific imaging conditions of the training set: the camera, the lighting, the skin tones present. When a new image arrives from a different device, accuracy drops sharply while the model remains confidently wrong. High accuracy on one dataset does not prove the model generalises.

### 2.3 Why high accuracy alone is not enough

A clinical user needs three things beyond a predicted label:

1. **Honest confidence** — a model that says it is 90% sure should be correct about 90% of the time; in practice deep networks are overconfident.
2. **An uncertainty signal** — the model should say when it does not know, rather than guessing on an unclear image.
3. **An explanation** — the model should show which part of the image influenced its decision, so the doctor can verify it looked at the lesion rather than at hair, a ruler mark or the background.

Accuracy alone gives none of these.

### 2.4 Motivation for the proposed work

Three separate lines of research exist: classifiers that are accurate, calibration methods that make confidence honest, and explanation methods that show regions of interest. What is missing is a single, practical system that combines all of them and is then tested on a dataset the model has never seen, to check whether it truly generalises. **TrustSkin AI is designed to fill this gap.**

### 2.5 Applications and significance

A trustworthy skin lesion system is useful wherever early screening is needed: assisting dermatologists in clinics, triaging patients in primary care, and supporting screening programs in underserved or rural areas. Because TrustSkin AI adds honest confidence, an explicit uncertainty signal, a visual explanation, and a test on unseen data, it aims to be reliable exactly where a plain classifier is not.

---

## 📖 3. Literature Survey

The work relevant to this project falls into three groups: skin lesion classification, model calibration and uncertainty, and visual explanation. A fourth group covers cross-dataset evaluation.

- **3.1 Skin lesion classification** — Tschandl et al. (2018) released **HAM10000**, a collection of 10,015 dermoscopic images across seven lesion classes, now the standard benchmark for this task. Esteva et al. (2017) showed that a single CNN can classify skin lesions with performance comparable to board-certified dermatologists. Haenssle et al. (2018) confirmed dermatologist-level melanoma detection with a CNN.

- **3.2 Calibration and uncertainty** — Guo et al. (2017) demonstrated that modern deep networks are poorly calibrated and proposed **Temperature Scaling**, a simple post-hoc rescaling of the softmax that makes confidence match accuracy. Gal and Ghahramani (2016) proposed **Monte Carlo Dropout**, which estimates predictive uncertainty by running the network several times with dropout enabled and measuring the spread of the predictions.

- **3.3 Visual explanation** — Selvaraju et al. (2017) introduced **Grad-CAM**, which produces a coarse heatmap of the image regions that most influenced a prediction. Chattopadhay et al. (2018) extended this to **Grad-CAM++**, which gives finer localisation and is better at handling objects of varying size. In the present project Grad-CAM++ supplies the heatmap that lets a doctor verify where the model looked.

### Summary of the gap

| Author and Year | Contribution | Limitation with respect to this project |
|---|---|---|
| Tschandl et al. (2018) | HAM10000: 7-class dermoscopic benchmark | Provides data and a classification task; no trustworthiness or calibration analysed |
| Esteva et al. (2017) | Dermatologist-level CNN classification | A single classifier; no honest confidence, no explanation, no unseen-data test |
| Guo et al. (2017) | Temperature scaling calibration | Calibration only; not combined with uncertainty, explanation or generalization |
| Gal & Ghahramani (2016) | Monte Carlo Dropout uncertainty | Uncertainty only; not combined with calibration, explanation or a reject rule |
| Selvaraju et al. (2017); Chattopadhay et al. (2018) | Grad-CAM and Grad-CAM++ heatmaps | Explainability only; no calibration, uncertainty or cross-dataset study |

**Position of the present work:** The reviewed work establishes that models are accurate, but each addresses only one of calibration, uncertainty, explanation or generalisation in isolation. What no study provides is a single system that combines all of them and then verifies itself on a dataset it has never seen. That combination and that verification are the contribution of this project.

---

## 🎯 4. Problem Statement

Skin lesion classifiers are accurate on the data they were trained on, but their real usefulness in clinics is limited. A model may be overconfident, may silently fail on unseen or unclear images, and gives no way for a doctor to check its reasoning. It is therefore not established how to combine an accurate classifier with honest confidence, an explicit uncertainty signal, a visual explanation and a check that the model generalises to a different dataset.

The problem can be separated into **four specific sub-problems**:

1. **Misleading confidence** — The reported softmax confidence is not a true probability; an overconfident wrong answer is dangerous in medicine.
2. **No uncertainty signal** — A single forward pass offers no way to know when the model is guessing on an unclear image.
3. **No explanation** — Black-box predictions give no way to verify the model focused on the lesion rather than on artifacts.
4. **No generalisation proof** — Accuracy is reported on the training population; the model is rarely tested on a different, never-seen dataset.

**Four research questions:**

- How accurately can a classifier trained on HAM10000 classify the seven lesion classes on its own test partition?
- Does temperature scaling reduce the gap between confidence and accuracy (calibration error)?
- Does the uncertainty estimate separate correct from incorrect predictions, and does a reject rule improve accuracy on the images the model chooses to answer?
- Does the trained and calibrated model still perform on PH2, an external dataset it has never seen, and do its trust signals remain meaningful?

**Specific objectives:**

- Train a classifier on HAM10000 with a lesion-aware, leak-free split.
- Calibrate its confidence with temperature scaling and report ECE before and after.
- Quantify prediction uncertainty with Monte Carlo Dropout.
- Combine the three signals into a **Trust Indicator** with a predict-or-reject rule.
- Evaluate the full system on the unseen PH2 dataset and report accuracy, coverage and ECE.

---

## ⚙️ 5. Methodology

The methodology is a controlled study. A model is trained on HAM10000, augmented with three trustworthiness modules (calibration, uncertainty, explanation), and then evaluated both on its own test partition and on the external PH2 dataset. An analysis of the reject rule shows how trust and accuracy behave together.

### 5.1 Datasets

- **HAM10000** (Tschandl et al., 2018) — public set of **10,015 dermoscopic images** in seven classes (`nv`, `mel`, `bkl`, `bcc`, `akiec`, `vasc`, `df`). Heavily imbalanced: the majority class (`nv`) has roughly 58× more samples than the minority (`df`).
- **PH2** (Mendonca et al., 2013) — public set of **200 dermoscopic images** (Common Nevus, Atypical Nevus, Melanoma) captured with a different device and population. **Never used during training**, so it tests true generalisation.

**Class mapping for external comparison:** PH2 has three classes while HAM10000 has seven, so the external comparison uses only the overlapping classes. HAM10000 `mel` ↔ PH2 `Melanoma`; HAM10000 `nv` ↔ both PH2 nevus classes (Common and Atypical Nevus). The remaining five HAM10000 classes (`bkl`, `bcc`, `akiec`, `vasc`, `df`) have no PH2 counterpart and are excluded from the external comparison.

### 5.2 Preprocessing and lesion-aware split

A **lesion-aware split** prevents data leakage. In HAM10000 one lesion can appear in several images, so the data are split by lesion ID into training (70%), validation (15%) and test (15%) with **zero lesion overlap**. Images are resized to **224 × 224** and normalised with **ImageNet statistics**. Training-only augmentation (flips, rotation, colour and lighting jitter) makes the model robust to realistic variation.

### 5.3 Classification model

A pretrained CNN backbone is fine-tuned with a **weighted cross-entropy loss** so that rare but clinically important classes are not ignored. A single strong model is used because the focus of the project is trust and generalisation, not comparing many architectures.

> **Note on architecture:** The synopsis nominates **EfficientNet-B3** (~12M parameters) as the classification model. The current codebase implements a **ResNet-50** and an **EfficientNet-B4** model factory (both ImageNet-pretrained) with a shared, dropout-ready classification head — selected by `--model` at training time. Both satisfy the same role in the pipeline.

### 5.4 Calibration module

**Temperature Scaling** (Guo et al., 2017) learns a single scalar temperature `T` that divides the logits before the softmax, softening the predicted distribution. `T` is fitted on the **validation set**. The improvement is measured by the **Expected Calibration Error (ECE)**: the average gap between confidence and accuracy.

```
p_i = softmax(z_i / T)
ECE = average |accuracy(bin) - confidence(bin)| over confidence bins
```

### 5.5 Uncertainty module

**Monte Carlo Dropout** (Gal and Ghahramani, 2016) runs the network **50 times** with dropout enabled and averages the predictions. The spread of these runs gives two measures:

- **Predictive entropy** — total uncertainty
- **Mutual information** — model uncertainty

High uncertainty marks images where the model should not answer.

### 5.6 Explanation module

For every prediction **Grad-CAM++** (Chattopadhay et al., 2018) produces a class-discrimination heatmap over the input image that highlights the regions whose gradients most increased the probability of the predicted class. The heatmap lets a doctor verify that the model's attention falls on the **lesion region** rather than on irrelevant artifacts such as hair, a ruler mark or the background. Such heatmaps are approximate, qualitative explanations of attention, not a literal read-out of the model's internal reasoning.

### 5.7 Predict-or-reject and the Trust Indicator

The three signals are combined into a **Trust Indicator**, a triple **T = (C, U, F)**:

- **C** — the temperature-scaled confidence of the predicted class (calibrated softmax probability, C ∈ [0, 1])
- **U** — the MC-Dropout predictive entropy (U ∈ [0, U-max])
- **F** — the explanation focus, the fraction of high-activation heatmap pixels that lie inside the lesion region (F ∈ [0, 1])

The decision rule and thresholds are fixed in advance on the HAM10000 validation set (**never tuned on PH2**):

| Trust Level | Rule | Meaning |
|---|---|---|
| 🟢 **HIGH TRUST** (answer) | C ≥ 0.7, U ≤ 0.2, F ≥ 0.5 | Model answers |
| 🔴 **LOW TRUST** (reject, "I don't know") | C < 0.5, **or** U ≥ 0.4, **or** F < 0.2 | Model declines to answer |
| 🟡 **REVIEW NEEDED** | All remaining cases | Specialist review recommended |

Raising the reject threshold on U reduces the number of answered images (**coverage**) while keeping only the more confident ones, which is expected to raise accuracy on the answered set. This explicit, pre-registered combination of the three signals is the main trust contribution of the project.

### 5.8 Evaluation metrics

| Metric | What it measures | Category |
|---|---|---|
| Accuracy | Overall proportion of images classified correctly | Detection |
| Macro F1-Score | Balance of precision and recall, each class weighted equally | Detection |
| Per-class F1 | Performance on each of the seven classes | Detection |
| ECE / MCE | Gap between confidence and accuracy (calibration) | Trustworthiness |
| Predictive Entropy | How uncertain the averaged prediction is | Trustworthiness |
| Coverage vs Accuracy | Accuracy on answered images as the reject threshold rises | Trustworthiness |
| External accuracy | Performance on PH2, a never-seen dataset | Generalisation |

### 5.9 Planned experimental comparison (ablation)

The comparison is an **ablation**: each trustworthiness module is added one at a time to the baseline (calibration, then the reject rule, then explanation), so that the isolated contribution of each module to accuracy, ECE and coverage can be measured.

| Model / Setting | Test Set | Accuracy | Macro F1 | ECE |
|---|---|---|---|---|
| Baseline | HAM10000 test | – | – | – |
| + Temperature Scaling | HAM10000 test | – | – | – |
| + Reject rule (low trust) | HAM10000 test | – | – | – |
| Calibrated model (external) | PH2 (unseen) | – | – | – |

> **Every value cell is intentionally left blank** and will be filled only from the actual runs. **No result is assumed in advance.** No fabricated results are included anywhere in this repository.

### 5.10 Expected difficulties and how they will be handled

| Expected difficulty | Planned response |
|---|---|
| Severe class imbalance biases the model | Weighted cross-entropy loss and macro-averaged evaluation |
| Model may overfit to the training population and fail on PH2 | Lesion-aware split, augmentation, dedicated external test on PH2 |
| Calibration may not transfer to the external dataset | Report ECE separately on HAM10000 and PH2 rather than assuming it transfers |
| The dataset is large for a student machine | Use an 8 GB GPU or Google Colab T4; fix a random seed for reproducibility |

---

## 🖥️ 6. Requirement (Hardware / Software / Other)

The project is computationally moderate because it uses a pretrained backbone rather than training a large model from scratch.

| Category | Requirement | Purpose |
|---|---|---|
| Hardware | NVIDIA GPU with CUDA support (lab workstation or Google Colab T4) | Training the model |
| Hardware | Minimum 8 GB RAM and about 10 GB free disk space | Storage and processing of image datasets |
| Software | Python 3.10 or above | Primary implementation language |
| Software | PyTorch | Training the classification model |
| Software | torchvision, Pillow, NumPy, pandas | Image loading, preprocessing and data handling |
| Software | pytorch-grad-cam | Grad-CAM++ heatmap generation |
| Software | scikit-learn, Matplotlib | Metrics, calibration plots and tabulation |
| Other | HAM10000 and PH2 (public, non-commercial research use) | Training and external testing data |

---

## 🔮 7. Conclusion and Future Work

Skin lesion classifiers are accurate on their training population, but accuracy alone is not enough in a clinical setting. The existing literature addresses classification, calibration, uncertainty and explanation mostly in isolation, and rarely verifies whether a model works on a dataset it has never seen. **TrustSkin AI** brings all of them together into one system: it trains a classifier on HAM10000, adds temperature scaling, Monte Carlo Dropout uncertainty and Grad-CAM++ heatmaps, combines them into a **Trust Indicator** with a predict-or-reject rule, and then tests the whole system on the external **PH2** dataset.

**Research contributions:**

1. A single, lightweight system that integrates calibration, Monte Carlo Dropout uncertainty and Grad-CAM++ explanation around one classifier.
2. An explicit, pre-thresholded Trust Indicator with a predict-or-reject rule that provides an honest *"I don't know"* option, allowing the model to decline rather than guess on unclear images.
3. An external evaluation on the never-seen PH2 dataset that directly tests whether the classifier and its trust signals generalise beyond the training population.

It should be stated plainly that the initial hypothesis may not be fully confirmed. If rejection gives little gain, or generalisation to PH2 is weaker than on HAM10000, that outcome is still valuable as a clear, reportable finding about the limits of current classifiers on unseen clinical data. The experiments are designed to report what is measured rather than to defend a prediction.

**Future work / extensions:**

- Add patient metadata (age, sex, lesion location) for more informed predictions.
- Optimise the model into a mobile screening app for rural or underserved areas.
- Use the uncertainty signal to drive an active-learning pipeline that selects the most informative images for expert labelling.
- Validate on additional external datasets and hospitals.

---

## 📚 8. References

1. Tschandl, P., Rosendahl, C. and Kittler, H., 2018. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions". *Scientific Data*, 5, 180161.
2. Esteva, A., Kuprel, B., Novoa, R.A., et al., 2017. "Dermatologist-level classification of skin cancer with deep neural networks". *Nature*, 542(7639), 115-118.
3. Haenssle, H.A., Fink, C., Schneiderbauer, R., et al., 2018. "Man against machine: Diagnostic performance of a deep learning convolutional neural network for dermoscopic melanoma recognition". *Annals of Oncology*, 29(8), 1836-1842.
4. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K.Q., 2017. "On calibration of modern neural networks". *ICML*, 1321-1330.
5. Gal, Y. and Ghahramani, Z., 2016. "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning". *ICML*, 1050-1059.
6. Selvaraju, R.R., Cogswell, B., Das, A., et al., 2017. "Grad-CAM: Visual explanations from deep networks via gradient-based localization". *ICCV*, 618-626.
7. Chattopadhay, A., Sarkar, A., Howlader, P. and Balasubramanian, V.N., 2018. "Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks". *IEEE WACV*, 839-847.
8. Tan, M. and Le, Q., 2019. "EfficientNet: Rethinking model scaling for convolutional neural networks". *ICML*, 6105-6114.
9. Mendonca, T., Ferreira, P.M., Marques, J.S., et al., 2013. "PH2 - A dermoscopic image database for research and benchmarking". *IEEE EMBC*, 5437-5440.

---

## 👥 9. Appendices

**Appendix A — Project Guide (Preference).** The group requests **Mr. Diwakar Shrivastava**, Department of Computer Science and Engineering, as the preferred project guide. The project lies entirely within the computer science domain, so no co-guide from another department is required. The topic was proposed by the group itself.

**Appendix B — Programming Skills of Group Members.** All four members know Python and Git, and the code is kept in a shared repository so that every experiment can be reproduced.

| Sr. No. | Name | Programming Skills | Primary Responsibility |
|---|---|---|---|
| 1 | Gaurav Yadav | Python, PyTorch, CNN | Model training and calibration module |
| 2 | Chetan Rawat | Python, OpenCV, torchvision, pillow | Data preparation, lesion-aware split, preprocessing |
| 3 | Kaushlendra Singh | Python, PyTorch, pytorch-grad-cam | MC Dropout uncertainty and Grad-CAM++ heatmaps |
| 4 | Devesh Upadhyay | Python, scikit-learn, Matplotlib, Pandas | Trust Indicator, reject-rule analysis, documentation |

---

## 📁 Project Structure

```text
tealis-skin-classification/
│
├── configs/                         # dataset_config · training_config · trust_config
│   ├── dataset_config.yaml
│   ├── training_config.yaml
│   └── trust_config.yaml
│
├── data/                            # Raw + processed dataset artifacts
│   ├── HAM10000/                    # Dermoscopic images + metadata (source)
│   ├── processed/                   # cleaned_metadata.csv · class_weights.json · report
│   └── splits/                      # train.csv · val.csv · test.csv (lesion-aware)
│
├── experiments/                     # Training runs, logs, checkpoints
│
├── scripts/
│   ├── train.py                     # Train a model
│   ├── evaluate.py                  # Metrics on a checkpoint
│   └── predict.py                   # Single image → calibrated prediction + trust report
│
├── src/
│   ├── config.py                    # YAML config loading
│   ├── data/
│   │   ├── prepare.py               # Validate · clean · balance · split
│   │   ├── dataset.py               # PyTorch Dataset over split CSVs
│   │   └── transforms.py            # Augmentation + normalization
│   ├── models/
│   │   ├── classifier.py            # Shared classification head (dropout-ready)
│   │   └── factory.py               # ResNet-50 / EfficientNet-B4 registry
│   ├── training/
│   │   ├── trainer.py               # AMP · early stopping · checkpointing
│   │   ├── losses.py                # Class-weighted cross-entropy
│   │   └── scheduler.py             # LR scheduling
│   ├── evaluation/
│   │   └── evaluator.py             # Macro-F1 · per-class report · confusion matrix
│   ├── trustworthiness/
│   │   ├── calibration.py           # Temperature scaling (ECE)
│   │   ├── uncertainty.py           # MC Dropout → predictive entropy
│   │   ├── explanation.py           # Grad-CAM++ heatmaps
│   │   └── trust_indicator.py       # Trust Indicator: HIGH / REVIEW / LOW
│   └── utils/                       # Logging · reproducibility
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/gauravdev95/tealis-skin-classification.git
cd tealis-skin-classification

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## 🚀 Usage

### Data Preparation

```bash
python -m src.data.prepare
```

### Training

Model training is computationally intensive and intended to run on a GPU environment such as Google Colab.

**ResNet-50**
```bash
python scripts/train.py --model resnet50
```

**EfficientNet-B4**
```bash
python scripts/train.py --model efficientnet_b4
```

After training, the best checkpoint (by validation macro-F1) is saved for evaluation and trustworthiness analysis.

### Evaluation

```bash
python scripts/evaluate.py --checkpoint experiments/<run>/best.pt --model resnet50
```

### Single Image Prediction + Trust Report

```bash
python scripts/predict.py --checkpoint experiments/<run>/best.pt --image path/to/lesion.jpg --model resnet50
```

Output includes:
- Calibrated prediction and confidence (temperature scaling)
- Uncertainty metrics (predictive entropy, mutual information via MC Dropout)
- Grad-CAM++ heatmap overlay
- Trust Indicator level (HIGH / REVIEW / LOW)
- JSON report saved to `experiments/<run>/predictions/`

---

## ✅ Current Implementation Status

### ✅ Completed

| Module | Component | Status |
|---|---|---|
| **Data Prep** | Dataset validation and cleaning | ✅ Done (verified, all checks pass) |
| | Class imbalance analysis (class weights) | ✅ Done |
| | Lesion-aware 70/15/15 split (zero leakage) | ✅ Done |
| | Preprocessing + augmentation pipeline | ✅ Done |
| | Data loader implementation | ✅ Done |
| **Model** | ResNet-50 implementation (ImageNet pretrained) | ✅ Done |
| | EfficientNet-B4 implementation (ImageNet pretrained) | ✅ Done |
| | Shared dropout-ready classification head | ✅ Done |
| | Training loop (AMP, early stopping, checkpointing) | ✅ Done |
| | Class-weighted cross-entropy loss | ✅ Done |
| | LR scheduler (Cosine / OneCycle / Plateau) | ✅ Done |
| **Calibration (5.4)** | Temperature Scaling | ✅ Done |
| | ECE computation | ✅ Done |
| | Temperature persistence (`temperature.txt`) | ✅ Done |
| **Uncertainty (5.5)** | MC Dropout (50 passes) | ✅ Done |
| | Predictive entropy / expected entropy | ✅ Done |
| | Mutual information | ✅ Done |
| **Explanation (5.6)** | Grad-CAM++ heatmaps | ✅ Done |
| | Heatmap overlay + save | ✅ Done |
| **Trust (5.7)** | Trust Indicator (HIGH / REVIEW / LOW) | ✅ Done |
| | Configurable thresholds | ✅ Done |
| **Infrastructure** | Configuration system (3 YAML) | ✅ Done |
| | CLI scripts (train / evaluate / predict) | ✅ Done |
| | Logging + reproducibility utilities | ✅ Done |

### ⏳ Pending / Next Steps

| Task | Priority | PDF Section |
|---|---|---|
| Full GPU training on HAM10000 | 🔴 HIGH | §5.3 |
| Model selection on validation (macro-F1) | 🔴 HIGH | §5.3 |
| Calibration experiments (ECE before/after) | 🟡 MEDIUM | §5.4 |
| Uncertainty analysis on test set | 🟡 MEDIUM | §5.5 |
| Grad-CAM++ qualitative analysis | 🟡 MEDIUM | §5.6 |
| Trust Indicator + reject-rule analysis (coverage vs accuracy) | 🟡 MEDIUM | §5.7 |
| **PH2 external validation (domain generalization)** | 🟡 MEDIUM | §5.1, §5.9 |
| Ablation results (baseline → +T → +reject → +external) | 🟡 MEDIUM | §5.9 |
| Web application / API | 🟢 LOW | §7 (future) |

---

## 🏷️ Tech Stack and Topics

`Python` · `PyTorch` · `torchvision` · `Deep Learning` · `CNN` · `ResNet-50` · `EfficientNet-B4` · `Transfer Learning` · `Skin Lesion Classification` · `Calibration` · `Temperature Scaling` · `ECE` · `Uncertainty Estimation` · `Monte Carlo Dropout` · `Grad-CAM++` · `Trustworthy AI` · `Explainable AI` · `Generalisation` · `HAM10000` · `PH2`

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It is **not a certified medical device** and has not undergone clinical validation. It is intended strictly as a **clinical decision-support tool** that assists, and never replaces, a clinician. Any prediction, confidence score, uncertainty estimate, heatmap, or Trust Indicator produced by this system should **not** be used as a substitute for diagnosis by a qualified medical professional. The final diagnostic and treatment judgement always rests with a qualified medical professional.

---

## 📜 License and Dataset Note

- **Datasets:** HAM10000 and PH2 — public, non-commercial research use.
- **Project team:** Gaurav Yadav, Chetan Rawat, Kaushlendra Singh, Devesh Upadhyay — Hindustan College of Science and Technology, Mathura.
- This project is intended for **educational/research use**. Clinical diagnosis requires a trained professional; AI here serves only as an assistive tool.
