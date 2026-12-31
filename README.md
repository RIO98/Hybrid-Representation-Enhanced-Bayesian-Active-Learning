<div align="center">

# Hybrid Representation-Enhanced Bayesian Active Learning

*Official PyTorch implementation of **IJCARS 2024**: "Hybrid Representation-Enhanced Sampling for Bayesian Active Learning in Musculoskeletal Segmentation of Lower Extremities"*

[![Springer IJCARS 2024](https://img.shields.io/badge/Springer-IJCARS%202024-0077b6)](https://link.springer.com/article/10.1007/s11548-024-03065-7)
[![arXiv](https://img.shields.io/badge/arXiv-2307.13986-b31b1b.svg)](https://arxiv.org/abs/2307.13986)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.13-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#overview) &middot;
[Updates](#updates) &middot;
[Installation](#installation) &middot;
[Quick Start](#quick-start) &middot;
[Results](#results) &middot;
[Supplementary](#supplementary-material) &middot;
[Citation](#citation)

</div>

---

## Updates

- **[2024-01-10]** Accepted by the *International Journal of Computer Assisted Radiology and Surgery (IJCARS)*!
- **[2023-07-28]** Preprint released on [arXiv:2307.13986](https://arxiv.org/abs/2307.13986).
- **[2023-04-28]** Added elastic distortion data augmentation.
- **[2023-04-23]** Added multiprocessing acceleration for active sample selection.
- **[2023-04-01]** Initial public release of the codebase.

## Overview

Manual annotation of 3D musculoskeletal (MSK) medical images is costly and time-consuming. This framework pairs **Bayesian U-Net** uncertainty estimation with a **hybrid representation-enhanced sampling strategy** that selects informative unlabeled samples combining:

- **Epistemic uncertainty** via Monte Carlo Dropout (implemented with memory-efficient online Welford statistics).
- **Density** (cosine coverage over the unlabeled pool) to prioritize representative samples.
- **Diversity** (low mutual information against already labeled training data) to avoid redundancy.

Evaluated on lower-extremity MRI (5-class), CT (23-class), and public thyroid ultrasound datasets using Dice Similarity Coefficient (DSC) and Reduced Annotation Cost (RAC).

<p align="center">
  <img src="figures/workflow.jpg" alt="BAL workflow" width="88%">
  <br>
  <em>Overall workflow of the proposed hybrid representation-enhanced Bayesian active learning framework.</em>
</p>

<p align="center">
  <img src="figures/selection_strategies.jpg" alt="Selection strategies" width="88%">
  <br>
  <em>Illustration of uncertainty-based and density-based selection mechanisms.</em>
</p>

<details>
<summary><b>Full Abstract</b></summary>
<br>

**Purpose:** Obtaining manual annotations to train deep learning (DL) models for auto-segmentation is often time-consuming. Uncertainty-based Bayesian active learning (BAL) is a widely adopted method to reduce annotation efforts. Based on BAL, this study introduces a hybrid representation-enhanced sampling strategy that integrates density and diversity criteria to save manual annotation costs by efficiently selecting the most informative samples.

**Methods:** Experiments are performed on two lower extremity (LE) datasets of MRI and CT images by a BAL framework based on Bayesian U-Net. Our method selects uncertain samples with high density and diversity for manual revision, optimizing for maximal similarity to unlabeled instances and minimal similarity to existing training data. We assess accuracy and efficiency using Dice and a proposed metric called reduced annotation cost (RAC). We further evaluate the impact of various acquisition rules on BAL performance and design an ablation study for effectiveness estimation.

**Results:** The proposed method showed superiority or non-inferiority to other methods on both datasets across two acquisition rules, and quantitative results reveal the pros and cons of the acquisition rules. Our ablation study in volume-wise acquisition shows that the combination of density and diversity criteria outperforms solely using either of them in musculoskeletal segmentation.

**Conclusion:** Our sampling method has proven efficient in reducing annotation costs in image segmentation tasks. The combination of the proposed method and our BAL framework provides a semi-automatic way for efficient annotation of medical image datasets.

</details>

## Repository Structure

```text
Hybrid-Representation-Enhanced-Bayesian-Active-Learning/
├── train_bcnn_w_valid.py           # Bayesian U-Net training with validation and logging
├── test.py                         # Batched MC Dropout inference and uncertainty estimation
├── bayesian_al_methods_vol.py      # Volume-wise active learning evaluation and selection
├── run_BayesianAL_auto_US.sh       # Slurm + Singularity end-to-end active learning script
├── examples/us_thyroid_segmentation/
│   └── preprocess.py               # Download and prepare the public thyroid ultrasound dataset
├── bal/
│   ├── dataloader/                 # 2D slice dataset loaders
│   ├── data/                       # Augmentation, normalization, and MetaImage I/O
│   ├── evaluator/                  # Case-wise Dice and uncertainty evaluators
│   ├── inference/                  # Batched volume MC Dropout inferencer
│   ├── models/                     # Bayesian U-Net, losses, Dice, and Welford MCSampler
│   ├── selector/                   # Random, uncertainty, density, diversity, and hybrid selectors
│   └── utils/                      # Logging, visualization, and helpers
├── figures/                        # Paper figures and result plots
├── ESM_2.zip                       # Electronic Supplementary Material (raw DSC/RAC tables)
└── requirements.txt                # Python dependencies
```

## Segmentation Backbone

We adopt a modified **Bayesian U-Net** based on [yuta-hi/pytorch_bayesian_unet](https://github.com/yuta-hi/pytorch_bayesian_unet), where MC Dropout predictive variance correlates strongly with segmentation errors.

<p align="center">
  <img src="figures/segment_model.jpg" alt="Bayesian U-Net architecture" width="85%">
  <br>
  <em>Architecture of the Bayesian U-Net segmentation backbone.</em>
</p>

<details>
<summary><b>Backbone Reference (Hiasa et al., IEEE TMI 2019)</b></summary>

```bibtex
@article{hiasa2019automated,
  title   = {Automated Muscle Segmentation from Clinical CT using Bayesian U-Net for Personalized Musculoskeletal Modeling},
  author  = {Hiasa, Yuta and Otake, Yoshito and Takao, Masaki and Ogawa, Takeshi and Sugano, Nobuhiko and Sato, Yoshinobu},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2019},
  doi     = {10.1109/TMI.2019.2940555}
}
```

</details>

## Installation

- Python 3
- NVIDIA GPU + CUDA / cuDNN (CPU supported for small tests)
- PyTorch `>= 1.13` (originally tested with PyTorch 1.13)

```bash
# Install PyTorch matching your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Quick Start

### Thyroid Ultrasound Example

We include a reproducible binary segmentation benchmark using the public 3D thyroid ultrasound dataset (15,186 slices from 16 patients, split 1:10:2:3 into training / unlabeled pool / validation / testing), contributed by T. Wunderling ([download page](https://opencas.webarchiv.kit.edu/?q=node/29)).

<p align="center">
  <img src="figures/thyroid_example.jpg" alt="Thyroid ultrasound example" width="60%">
</p>

<details>
<summary><b>Dataset Reference (Wunderling et al., SPIE 2017)</b></summary>

```bibtex
@inproceedings{wunderling2017comparison,
  title        = {Comparison of thyroid segmentation techniques for 3D ultrasound},
  author       = {Wunderling, Tom and Golla, B and Poudel, Prabal and Arens, Christoph and Friebe, Michael and Hansen, Christian},
  booktitle    = {Medical Imaging 2017: Image Processing},
  volume       = {10133},
  pages        = {346--352},
  year         = {2017},
  organization = {SPIE}
}
```

</details>

#### 1. Download and preprocess data

```bash
python examples/us_thyroid_segmentation/preprocess.py
```

#### 2A. Run on a Slurm + Singularity cluster

Edit `simg_path`, `project_dir`, and `node` in `run_BayesianAL_auto_US.sh`, then launch:

```bash
bash run_BayesianAL_auto_US.sh
```

#### 2B. Run on a single local GPU (stage 1 example)

```bash
EXP_DIR=./examples/us_thyroid_segmentation/preprocessed
COMMON=volume/seed_0/4layer/simi_mi

# 1. Train Bayesian U-Net (add --amp for optional mixed precision)
python train_bcnn_w_valid.py \
  --data_root ${EXP_DIR}/us_thyroid \
  --train_patients ${EXP_DIR}/experiments/${COMMON}/id-list_trial-1_training-0.txt \
  --valid_patients ${EXP_DIR}/experiments/${COMMON}/id-list_trial-1_validation-0.txt \
  --model_save_dir ${EXP_DIR}/logs/${COMMON}/stage1_iter5000 \
  --iteration 5000 --valid_freq 500 --n_classes 2 --loss_func focal --n_layers 4 --seed 0

# 2. Batched MC Dropout inference on the unlabeled pool ("databank")
python test.py \
  --data_root ${EXP_DIR}/us_thyroid \
  --slice_list ${EXP_DIR}/experiments/${COMMON}/id-list_trial-1_databank-0.txt \
  --pred_save_dir ${EXP_DIR}/results/${COMMON}/stage1_iter5000/databank \
  --model_save_dir ${EXP_DIR}/logs/${COMMON}/stage1_iter5000 \
  --n_layers 4 --n_classes 2 --batch_size 16

# 3. Select new samples via hybrid representation-enhanced BAL
python bayesian_al_methods_vol.py \
  --stage 1 --mode databank --method simi_mi --exp volume --seed 0 --n_layers 4 \
  --coef 0.5 --iteration 5000 --increment 1 --buffer_size 6 --n_classes 2 \
  --image_root ${EXP_DIR}/us_thyroid \
  --pred_save_root ${EXP_DIR}/results/${COMMON}/stage1_iter5000 \
  --eval_save_root ${EXP_DIR}/eval/${COMMON} \
  --txt_save_root ${EXP_DIR}/experiments/${COMMON}
```

### Supported Acquisition Strategies (`--method`)

| Key | Strategy | Description |
| :--- | :--- | :--- |
| `random` | Random | Uniformly samples from the top-uncertainty buffer |
| `unc` | Uncertainty | Picks highest MC Dropout uncertainty cases |
| `simi` | Density | Maximizes cosine coverage over the unlabeled pool |
| `mi` | Diversity | Balances uncertainty against mutual information to labeled data |
| `simi_mi` | **Hybrid (Ours)** | Jointly optimizes density coverage and diversity redundancy |

## Results

### T1-Weighted MRI Dataset (5-class)

<p align="center">
  <img src="figures/mr_dataset.jpg" alt="MRI coronal views" width="65%">
  <br>
  <em>Coronal views of the lower-extremity T1-weighted MRI dataset.</em>
</p>

<p align="center">
  <img src="figures/mr_4layer_dice_var_lineplot_ver2.jpg" alt="MRI DSC results" width="75%">
  <br>
  <em>DSC comparison across acquisition rules on the MRI dataset.</em>
</p>

### CT Dataset (23-class)

<p align="center">
  <img src="figures/ct_dataset.jpg" alt="CT coronal views" width="65%">
  <br>
  <em>Coronal views of the lower-extremity CT dataset.</em>
</p>

<p align="center">
  <img src="figures/ct_4layer_dice_var_lineplot_ver2.jpg" alt="CT DSC results" width="75%">
  <br>
  <em>DSC comparison across acquisition rules on the CT dataset.</em>
</p>

### Ablation Study

<p align="center">
  <img src="figures/table.png" alt="Ablation study table" width="60%">
</p>

## Supplementary Material

- [`ESM_2.zip`](ESM_2.zip) contains the paper's Electronic Supplementary Material with raw case-wise and volume-wise DSC/RAC evaluation spreadsheets (`raw_dsc_rac_data/`).

## Citation

If you use this code in your research, please cite:

```bibtex
@article{li2024hybrid,
  title     = {Hybrid representation-enhanced sampling for Bayesian active learning in musculoskeletal segmentation of lower extremities},
  author    = {Li, Ganping and Otake, Yoshito and Soufi, Mazen and Taniguchi, Masashi and Yagi, Masahide and Ichihashi, Noriaki and Uemura, Keisuke and Takao, Masaki and Sugano, Nobuhiko and Sato, Yoshinobu},
  journal   = {International Journal of Computer Assisted Radiology and Surgery},
  pages     = {1--10},
  year      = {2024},
  publisher = {Springer},
  doi       = {10.1007/s11548-024-03065-7}
}
```

## License

This project is released under the [MIT License](LICENSE).
