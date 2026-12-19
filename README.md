# 🔍 ViT-based Anomaly Detection (MVTec Metal Nut)

[![Model](https://img.shields.io/badge/Model-Hugging%20Face-blue)](https://huggingface.co/Sathya77/ViT_MvTec)

This model detects **defects in metal nuts** using **Vision Transformer (ViT) embeddings + kNN anomaly scoring**.  
It separates *good* parts from *defective* ones by analyzing the **distribution of anomaly scores**.
This project uses Vision Transformer (ViT, google/vit-base-patch16-224) to extract robust image embeddings.
Adapted it to a 4-channel input (RGB + edges): the patch-embedding convolution gets a 4th input channel whose weights start as the mean of the RGB filters. The ViT is used as a frozen feature extractor; no gradient training is needed for the kNN scoring.
Embeddings are scored via k-Nearest Neighbors (kNN), where outliers yield higher anomaly scores.
Preprocessing includes 224×224 resizing, Canny edge maps, and normalization.
Evaluation uses AUROC per defect type, and accuracy, precision and recall at a threshold taken from the good parts.
Visual results highlight Top-K most normal and most anomalous samples for interpretability.

---

## 🔁 Pipeline

```mermaid
flowchart LR
    A[Metal nut image] --> B[Resize 224x224]
    B --> C[RGB + Canny edge map<br/>4 channels]
    C --> D[ViT encoder<br/>google/vit-base-patch16-224]
    D --> E[CLS embedding]
    E --> F[kNN distance to<br/>good training embeddings]
    F --> G{Score above the limit<br/>from the good parts?}
    G -- yes --> H[Defective]
    G -- no --> I[Good]
```

---

## 📂 Dataset
- **Source**: MVTec Anomaly Detection dataset (metal nut subset).  
- **Structure**:  
  - `train/` → only *good* samples  
  - `test/` → mixture of *good* and *defective* samples  

---

## 🏗️ Model Overview
 - This model is a Vision Transformer (ViT) + k-Nearest Neighbors (kNN) anomaly detection pipeline trained and evaluated on the MVTec Anomaly Detection dataset.Unlike standard supervised classification, this approach learns feature embeddings of normal and defective objects, then applies distance-based anomaly scoring with kNN. The model is designed to detect subtle manufacturing defects such as:

          Scratches, Contamination, Surface defects, Structural anomalies
   
 - The core idea is that normal samples cluster closely in embedding space, while defective ones appear as outliers with higher anomaly scores.

---

## 📊 Measured results

`python evaluate.py path/to/metal_nut` on the MVTec AD metal nut test set (22 good and 93 defective images), with the
220 good training images as the reference:

| Defect type | AUROC |
|---|---|
| flip | 1.000 |
| scratch | 0.929 |
| color | 0.857 |
| bent | 0.758 |
| **all defects** | **0.884** |

| Threshold | Accuracy | Precision | Recall |
|---|---|---|---|
| mean + 1·std of the good training parts (default) | 78.3% | 93.6% | 78.5% |
| mean + 2·std of the test scores (the notebook) | 23.5% | 100% | 5.4% |

The notebook's threshold finds only 5 of the 93 defects: most test images are defective, so they raise the mean and
the spread that the limit is computed from. The default threshold uses the good parts only.

## 📊 Example Results (from the notebook)

### Good Samples (Low Scores ~8–9)

![image](https://cdn-uploads.huggingface.co/production/uploads/655f80497a5b2bd654dea077/Q1lss_dfHzTuu5vFW5qsX.png)


---

### Defective Samples (High Scores ~16–18)


![image](https://cdn-uploads.huggingface.co/production/uploads/655f80497a5b2bd654dea077/7FZsulty74paS2kN9oHeq.png)

---

### 📈 Anomaly Score Distribution


![image](https://cdn-uploads.huggingface.co/production/uploads/655f80497a5b2bd654dea077/UyBj3WXniWxqYU-3bZMKf.png)

---

## 🚀 Usage
```python
from defect_detection.images import embed_images, list_images
from defect_detection.model import load_feature_extractor
from defect_detection.scoring import anomaly_scores, fit_knn, training_threshold

model = load_feature_extractor()                          # the 4-channel ViT
knn = fit_knn(embed_images(model, list_images("metal_nut/train")))
scores = anomaly_scores(knn, embed_images(model, list_images("metal_nut/test")))
defective = scores > training_threshold(knn)
```

## Repository

| File | What it is |
|---|---|
| `score_images.py` | Score your own images against a folder of good ones |
| `evaluate.py` | Measure AUROC, precision and recall on an MVTec AD category |
| `defect_detection/` | Preprocessing, the 4-channel ViT, scoring and metrics |
| `ViT_MvTec.ipynb` | Data preparation (RGB + Canny edges, 4 channels), 4-channel ViT adaptation, embedding extraction, kNN scoring, thresholding and visualisation |

The fitted kNN model and training embeddings are on [Hugging Face](https://huggingface.co/Sathya77/ViT_MvTec).

## Score your own images

```bash
python score_images.py path/to/images/ --good path/to/metal_nut/train/
```

`--good` is a folder of defect-free images of the same part. They become the reference the new images are compared
with, and the threshold is taken from them too (mean + 1·std of each good image's distance to the other good images).

> The notebook did not copy the first layer's bias when it added the 4th channel, so its embeddings used a random bias.
> `defect_detection/model.py` keeps the bias. The `knn.pkl` and `train_embeddings.npy` on Hugging Face were rebuilt
> with it on 2026-12-19; copies downloaded before that do not match this model.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook ViT_MvTec.ipynb
```

## Limitations

- Trained and evaluated on one MVTec AD category (metal nut); other categories need their own good-sample embeddings.
- The decision threshold comes from the good training parts; it is not tuned per defect type. Bent parts are the
  hardest to find (AUROC 0.758).
- The method scores whole images: it says *whether* a part is defective, not *where* the defect is.
