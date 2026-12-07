<h1 align="center">Spatiotemporal Message Flow Adapter for Generalizable Face Forgery Detection</h1>

<div align="center">
  <strong>Kairui Shang</strong>&emsp;
  <strong>Xiang Wang</strong>&emsp;
  <strong>Jiaran Zhou</strong>&emsp;
  <strong><a href="https://yuezunli.github.io/">Yuezun Li</a></strong><sup>*</sup>
</div>

<div align="center">
  School of Computer Science and Technology, Ocean University of China
</div>

<div align="center">
  <small><sup>*</sup>Corresponding author</small>
</div>
<br>

<div align="center">
  <a href="https://arxiv.org/abs/2611.35885"><img src="https://img.shields.io/badge/arXiv-2611.35885-red"></a>
  <a href="https://img.shields.io/badge/Python-3.10-green"><img src="https://img.shields.io/badge/Python-3.10-green"></a>
  <a href="https://img.shields.io/badge/PyTorch-2.x-blue"><img src="https://img.shields.io/badge/PyTorch-2.x-blue"></a>
</div>
<br>

<p align="center">
  <!-- TODO: add the STFlow overview figure here, e.g. asset/stflow_overview.png -->
</p>

## 📢 Update

- **[12/2026]**: Release of the STFlow training and inference code.
- **[11/2026]**: The paper has been submitted to [arXiv](https://arxiv.org/abs/2611.35885).

---

## 📖 Introduction

To address this gap, we propose the **S**patial-**T**emporal Message **Flow** Adapter (**STFlow**), a framework that enhances spatiotemporal evidence modeling by bidirectional message flow between adapters and CLIP. Our framework has three key designs: 

1) **Spatial Adapter.** We use two groups of learnable queries to capture diverse spatial forgery traces. Component queries are anchored to the eye, nose, mouth, and skin regions to guide attention toward specific facial components, while forgery queries capture diverse manipulation traces. 
2) **Temporal Adapter.** For each spatial token position, we apply self-attention across frames to model temporal dependencies and capture interframe inconsistencies, with contrastive learning supervision. 
3) **Bidirectional Message Flow.** Both adapters receive CLIP features and feed the spatial and temporal cues they extract back into CLIP. This shared pathway enables the adapters to interact indirectly through the CLIP features they refine.

<p align="center">
  <a href="asset/pipeline.pdf">
    <img src="asset/pipeline.png" alt="STFlow pipeline" width="90%">
  </a>
</p>

---

## 📊 Results

Video-level AUC (%) on unseen datasets.

| Method | CDF-v2 | DFDC | DFDCP | DFD | WDF | Avg. |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| STFlow (bs=8)  | 95.34 | 84.97 | 91.63 | 98.74 | 89.12 | 91.96 |
| STFlow (bs=16) | 96.86 | 86.36 | 93.34 | 98.12 | 89.22 | 92.78 |

---

## ⚙️ Installation

### Environment

We recommend Anaconda.

```bash
git clone https://github.com/OUC-VAS/STFlow
cd STFlow

conda env create -f environment.yml
conda activate STFlow
```

The implementation was developed with:

```text
- Python 3.10.18
- PyTorch 2.6.0
- CUDA 11.7
- GPU RTX 3090
```

---

## 📦 Data Preparation

### 1. Datasets

Please download our preprocessed datasets and place them under a single data
root. The data were processed with RetinaFace, with one frame sampled every 10
frames. Dataset links are provided below:

| Dataset | Usage | Link |
|---|---|---|
| FaceForensics++ (c23) | Training / validation | [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main) |
| Celeb-DF-v2 | Cross-dataset evaluation | [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main) |
| DFDC | Cross-dataset evaluation | [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main) |
| DFDCP | Cross-dataset evaluation | [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main) |
| DFD | Cross-dataset evaluation | [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main) |
| WDF | Cross-dataset evaluation | [Download](https://huggingface.co/datasets/xingjunm/WildDeepfake/tree/main) |

Expected layout:

```text
data/
├── FaceForensics++/
│   ├── original_sequences/
│   └── manipulated_sequences/
├── Celeb-DF-v2_RetinaFace/
├── DFDC_RetinaFace/
├── DFDCP_RetinaFace/
├── DFD_RetinaFace/
└── WDF/
```

### 2. Dataset JSON indexes

The loader expects one JSON index per dataset, for example:

```text
dataset_json/
├── FaceForensics++/FaceForensics++.json
├── Celeb-DF-v2_RetinaFace/Celeb-DF-v2_RetinaFace.json
├── DFDC_RetinaFace/DFDC_RetinaFace.json
├── DFDCP_RetinaFace/DFDCP_RetinaFace.json
├── DFD_RetinaFace/DFD_RetinaFace.json
└── WDF/WDF.json
```

Each video entry should follow this structure:

```json
{
  "video_id": {
    "label": "FF-real",
    "frames": [
      "data/FaceForensics++/original_sequences/youtube/c23/frames/000/000.png"
    ]
  }
}
```

### 3. Component masks (only train)

We provide the preprocessed component masks. Please download them from: [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main)
and place them under:
```text
data/
└── 2D-FAN/
      ├── component_masks/
      └── keypoints/
```

Alternatively, you can generate the masks yourself with 2D-FAN.


### 4. Forgery masks (only train)

We provide the preprocessed mask_v2 files. Please download them from: [Download](https://huggingface.co/datasets/shangkairui/STFlow_data/tree/main)
and place them under:

```text
data/
└── mask_v2/
```

Alternatively, you can generate the mask_v2 files yourself:

We generate mask_v2 from the 81-point landmarks by building a convex hull, eroding it by 5 pixels, and rasterizing the coverage to a `24 × 24` grid. Each frame stores the binary mask, and a validity flag. We process the four FF++ manipulation methods.

---

## 📥 Pretrained Weights

Download pre-trained weights

| Weight | Description | Link |
|---|---|---|
| STFlow detector | `STFlow.pth` | [Google Drive](https://drive.google.com/file/d/1IFHggLHMyntxTAG0RcCk5o0iSB-1WIo1/view?usp=sharing) |
| CLIP ViT-L/14-336 | vision backbone | [Google Drive](https://drive.google.com/file/d/1r6y92MeUJj1PxgRsZjmzaIVjrwsf1O2q/view?usp=sharing) |
| LLaVA vision tower | `vision_tower.pth` | [Google Drive](https://drive.google.com/file/d/1SDA9OIxRPxtVrwk9Ig414gyeVyEqt8jv/view?usp=sharing) |

Place the STFlow checkpoint at:

```text
./checkpoints/STFlow/STFlow.pth
```

Place the CLIP model at:

```text
./clip
```

Place the LLaVA vision tower at:

```text
./utils/weights/vision_tower.pth
```

---

## 🚀 Training

Before training, update the dataset paths in `config/train.yaml`:

```yaml
dataset_json_folder: '/patch/dataset_json/FaceForensics++'
mask_v2_dir: '/patch/data/mask_v2'
cdf_test_json_folder: '/patch/dataset_json/Celeb-DF-v2_RetinaFace'
```

```bash
python stage_1_detection.py
```

---

## 🔍 Inference

Before inference, update the dataset paths in `config/test.yaml`:

```yaml
test_dataset: [Celeb-DF-v2_RetinaFace]
dataset_json_folder: '/patch/dataset_json/Celeb-DF-v2_RetinaFace'
```

```bash
python stage_1_detection_inference.py \
  --ckpt /patch/checkpoints/STFlow/best_test_auc.pth \
  --config config/test.yaml \
  --out-csv /patch/results/stflow_cdf.csv
```

---

## 🙏 Acknowledgements

We would like to thank the contributors of [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench), [CLIP](https://github.com/openai/CLIP) and [M2F2-Det](https://github.com/CHELSEA234/M2F2_Det) repositories, for their open research and contributions.

---

## 📝 Citation

If you find this code useful, please cite our paper:

```bibtex
@misc{shang2026spatiotemporalmessageflowadapter,
      title={Spatiotemporal Message Flow Adapter for Generalizable Face Forgery Detection}, 
      author={Kairui Shang and Xiang Wang and Jiaran Zhou and Yuezun Li},
      year={2026},
      eprint={2611.35885},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.35885}, 
}
```

---

## 📄 License

This repository is licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). This repository is intended for academic research use only. Commercial use is prohibited. Please refer to the LICENSE file for more details.

---

<p align="center">
  ⭐ If you find this project useful, please consider giving it a star.
</p>
