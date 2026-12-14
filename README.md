# 🔍 ViT-based Anomaly Detection (MVTec Metal Nut)

[![Model](https://img.shields.io/badge/Model-Hugging%20Face-blue)](https://huggingface.co/Sathya77/ViT_MvTec)

This model detects **defects in metal nuts** using **Vision Transformer (ViT) embeddings + kNN anomaly scoring**.  
It separates *good* parts from *defective* ones by analyzing the **distribution of anomaly scores**.
This project uses Vision Transformer (ViT, google/vit-base-patch16-224) to extract robust image embeddings.
Adapted it to a 4-channel input (RGB + edges): the patch-embedding convolution gets a 4th input channel whose weights start as the mean of the RGB filters. The ViT is used as a frozen feature extractor; no gradient training is needed for the kNN scoring.
Embeddings are scored via k-Nearest Neighbors (kNN), where outliers yield higher anomaly scores.
Preprocessing includes 224×224 resizing, Canny edge maps, and normalization.
Evaluation uses anomaly score distribution, thresholding (mean + 2·std), and accuracy metrics.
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
    F --> G{Score above<br/>mean + 2·std?}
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

## 📊 Example Results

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
from transformers import ViTModel
import joblib, numpy as np, torch

# Load model + embeddings
model = ViTModel.from_pretrained("Sathya77/ViT_MvTec")
from huggingface_hub import hf_hub_download
knn = joblib.load(hf_hub_download("Sathya77/ViT_MvTec", "knn.pkl"))
train_embeddings = np.load(hf_hub_download("Sathya77/ViT_MvTec", "train_embeddings.npy"))

# Inference
with torch.no_grad():
    outputs = model(pixel_values=batch)
    emb = outputs.last_hidden_state[:, 0, :]
dists, _ = knn.kneighbors(emb)
score = dists.mean(axis=1)
```

## Repository

| File | What it is |
|---|---|
| `ViT_MvTec.ipynb` | Data preparation (RGB + Canny edges, 4 channels), 4-channel ViT adaptation, embedding extraction, kNN scoring, thresholding and visualisation |

The fitted kNN model and training embeddings are on [Hugging Face](https://huggingface.co/Sathya77/ViT_MvTec).

## Score your own images

```bash
python score_images.py path/to/images/
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook ViT_MvTec.ipynb
```

## Limitations

- Trained and evaluated on one MVTec AD category (metal nut); other categories need their own good-sample embeddings.
- The decision threshold (mean + 2·std of the scores) is set from the data, not tuned per defect type.
- The method scores whole images: it says *whether* a part is defective, not *where* the defect is.
