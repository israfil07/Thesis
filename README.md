# Evaluating Visual Explainability in E-commerce Image Classification Using Explainable AI Techniques

This repository holds the code for my thesis. It is one Jupyter notebook that runs the full experimental pipeline: data preparation, CNN training, evaluation, Grad-CAM / Grad-CAM++ explainability analysis, a multimodal (image + BERT text) extension, and the revision experiments that respond to peer review.

> **Author:** _Md. Israfil Kholil_ · _Daffodil International University_ · _2026_
> **Thesis:** _Multimodal Error Analysis of Deep Learning Models forFashion Product Image Classification Using Explainable AI_

---

## Overview

| Item | Choice |
|---|---|
| Dataset | [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) (Kaggle, `paramaggarwal/fashion-product-images-dataset`) |
| Task | Product category classification (`articleType`, top 20 classes, max 1,500 images per class) |
| Image models | ResNet-50 and MobileNetV2 (ImageNet transfer learning, `IMAGENET1K_V2`) |
| Text model | `bert-base-uncased` (late fusion with each CNN) |
| XAI techniques | Grad-CAM and Grad-CAM++ (implemented from scratch); Text Grad-CAM for BERT |
| Evaluation | Accuracy, precision, recall, F1, top-3 accuracy, confusion matrices, calibration (ECE), McNemar test, bootstrap CIs, TOST equivalence |
| XAI evaluation | Faithfulness (deletion / insertion AUC, normalised, with shape-matched baselines), localisation (focus ratio, pointing game), model agreement (CAM IoU) |
| Limitation analysis | Class imbalance, low-data classes, label noise, complex backgrounds, fine-grained confusion, spurious attention, over-confidence |

## Notebook structure

`Thesis_v3_with_BERT.ipynb` is organised into numbered sections that must run **in order**, because later sections reuse the data splits, trained models and Grad-CAM objects from earlier ones.

| Section | Content |
|---|---|
| 1 | Setup: imports, experiment configuration (`CONFIG`), seeds, device |
| 2 | Dataset download (kagglehub) and metadata cleaning |
| 3 | Exploratory data analysis |
| 4 | Class selection, image caching (256×256), background-complexity scoring |
| 5 | Stratified 70 / 15 / 15 train / validation / test split |
| 6 | PyTorch `Dataset` and data augmentation |
| 7 | Model definitions (ResNet-50, MobileNetV2) |
| 8 | Training (AdamW, cosine LR, mixed precision, early stopping) |
| 9 | Evaluation and model comparison |
| 10 | Confidence and calibration analysis |
| 11 | Grad-CAM and Grad-CAM++ implementation |
| 12 | Qualitative heatmap analysis |
| 13 | Quantitative explainability evaluation |
| 14 | Error-pattern and limitation analysis |
| 15 | Save results and automatic thesis summary |
| 16 | Additional robustness experiments: normalised faithfulness, CPU vs GPU latency, label-noise review, class-definition experiments |
| 17 | Multimodal classification: image + text (BERT), with image and text Grad-CAM |
| 18 | Revision experiments for the peer-review report: near-duplicate detection and group-aware split, multi-seed training, paired model comparison, blind label review, size-normalised attention, shape-matched faithfulness baselines, error-taxonomy sensitivity, reproducibility package |

## How to run

### Option A: Kaggle (easiest)
1. Create a new notebook and import `Thesis_v3_with_BERT.ipynb`.
2. Attach the dataset `paramaggarwal/fashion-product-images-dataset`.
3. Settings → Accelerator → **GPU (T4)**, and turn **Internet on** (needed for pretrained weights and BERT).
4. **Run All**.

### Option B: Google Colab
1. Open the notebook in Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Uncomment `!pip install -q kagglehub` in cell 1.1 if it is missing. kagglehub may ask you to sign in to Kaggle.
4. **Run All**. The full dataset is about 25 GB, so check that the runtime has enough disk space.

### Option C: Local machine
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook Thesis_v3_with_BERT.ipynb
```
An NVIDIA GPU is strongly recommended. Training on CPU is very slow.

### Runtime switches
- `CONFIG` (cell 1.3): classes, image size, batch size, epochs, learning rate, seed and other settings.
- `RUN_RETRAIN_EXPERIMENTS = False` (Section 16.5) skips the retraining experiments and saves about 25–35 minutes on a T4.
- `MM_CONFIG["text_modes"] = ["masked"]` (Section 17.2) halves the multimodal runtime. `"text_model": "distilbert-base-uncased"` is a faster alternative.
- Model checkpoints are cached in `thesis_outputs/`, so restarting the notebook does not retrain models that already exist.

## Outputs

Everything is written to `thesis_outputs/` (this folder is not in the repository; see `.gitignore`):

- `figures/`: all thesis figures (EDA, training curves, confusion matrices, Grad-CAM heatmaps, faithfulness curves)
- `model_comparison.csv`, `*_per_class_report.csv`, `*_test_predictions.csv`, `*_confused_pairs.csv`
- `xai_metrics.csv`, `xai_summary.csv`, `*_error_taxonomy.csv`, `suspected_label_noise.csv`
- `accuracy_by_background.csv`, `accuracy_by_baseColour.csv`, `accuracy_by_gender.csv`, `accuracy_by_usage.csv`
- `thesis_summary.json`: key numbers from all sections
- `revision/reproducibility_package/`: configuration table, environment and pinned `requirements.txt`, split IDs, near-duplicate pairs, label-review sheets

## Main results (image-only models, Section 15)

Original random split, seed 42, test set:

| Metric | ResNet-50 | MobileNetV2 |
|---|---|---|
| Accuracy | 95.20% | 94.59% |
| Macro F1 | 0.9575 | 0.9523 |
| Top-3 accuracy | 99.61% | 99.52% |
| ECE | 0.0166 | 0.0164 |
| Parameters | 23.55 M | 2.25 M |
| GPU latency | 6.44 ms/img | 5.21 ms/img |
| Insertion / deletion AUC | 0.793 / 0.242 | 0.793 / 0.228 |
| Grad-CAM focus on product (correct / wrong) | 0.665 / 0.694 | 0.603 / 0.621 |

- McNemar test between the two models: p = 0.083. Mean Grad-CAM IoU between the models: 0.497.
- The weakest classes are Casual Shoes, Sports Shoes, Sandals and Tops. Most errors are fine-grained confusions (Casual ↔ Sports Shoes, Tshirts → Tops).
- 26 test images were flagged as possible label noise.

> The results from Sections 16–18 (multimodal BERT models, group-aware split, multi-seed runs) are printed by the notebook and saved to `thesis_summary.json` and the revision summary. Section 18 uses the group-aware split as the main split. See the thesis for the final reported numbers.

## Reproducibility

- All random seeds are fixed (`seed = 42`; Section 18 also uses seeds 7 and 123).
- cuDNN is set to deterministic mode.
- Section 18.9 exports the complete configuration table, software versions, the exact train / validation / test IDs for both splits, and a pinned `requirements.txt`.
- The original run used PyTorch 2.11.0 (CUDA 13.0) on an NVIDIA T4.

## Dataset and licence

The dataset is **not** included in this repository. It is downloaded automatically from Kaggle with `kagglehub`. Please follow the licence and terms of use shown on the [dataset page](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset).

The code in this repository is released under the licence in [`LICENSE`](LICENSE).

## Citation

If you use this code, please cite the thesis:

```bibtex
@mastersthesis{yourname2026xai,
  author = {Your Name},
  title  = {Evaluating Visual Explainability in E-commerce Image Classification Using Explainable AI Techniques},
  school = {Your University},
  year   = {2026}
}
```
