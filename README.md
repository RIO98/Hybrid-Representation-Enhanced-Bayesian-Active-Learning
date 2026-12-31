# Bayesian Active Learning in MSK Segmentation

[![IJCARS 2024](https://img.shields.io/badge/Springer-IJCARS%202024-blue)](https://link.springer.com/article/10.1007/s11548-024-03065-7)
[![arXiv](https://img.shields.io/badge/arXiv-2307.13986-b31b1b.svg)](https://arxiv.org/abs/2307.13986)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This is a PyTorch implementation for the paper "Hybrid Representation-Enhanced Sampling 
for Bayesian Active Learning in Musculoskeletal Segmentation of Lower Extremities."
* Workflow of our BAL framework.
<p align="center">
  <img src="figures/workflow.jpg" width="800">
</p>

* Mechanism of uncertainty-based and density-based selection strategies (previous work).
<p align="center">
  <img src="figures/selection_strategies.jpg" width="800">
</p>

## Updates
* [2024-01-10] The paper was accepted by IJCARS!
* [2023-07-28] Manuscript uploaded (https://arxiv.org/abs/2307.13986).
* [2023-04-28] Update data augmentation code for elastic distortion.
* [2023-04-23] Update multiprocessing code for acceleration.
* [2023-04-01] The codebase [Hybrid-Representation-Enhanced-Bayesian-Active-Learning](https://github.com/RIO98/Hybrid-Representation-Enhanced-Bayesian-Active-Learning) has been uploaded.

## Abstract
Purpose: Obtaining manual annotations to train deep learning (DL) models for auto-segmentation is often time-consuming.
Uncertainty-based Bayesian active learning (BAL) is a widely adopted method to reduce annotation efforts.
Based on BAL,
this study introduces a hybrid representation-enhanced sampling strategy
that integrates density and diversity criteria
to save manual annotation costs by efficiently selecting the most informative samples.

Methods:
The experiments are performed on two lower extremity (LE)
datasets of MRI and CT images by a BAL framework based on Bayesian U-net.
Our method selects uncertain samples with high density and diversity for manual revision,
optimizing for maximal similarity to unlabeled instances and minimal similarity to existing training data.
We assess accuracy and efficiency using Dice and a proposed metric called reduced annotation cost (RAC).
We further evaluate the impact of various acquisition rules on BAL performance
and design an ablation study for effectiveness estimation.

Results:
The proposed method showed superiority or non-inferiority to other methods on both datasets across two acquisition rules,
and quantitative results reveal the pros and cons of the acquisition rules.
Our ablation study in volume-wise acquisition shows
that the combination of density and diversity criteria outperforms
solely using either of them in musculoskeletal segmentation.

Conclusion: Our sampling method has proven efficient in reducing annotation costs in image segmentation tasks.
The combination of the proposed method and our BAL framework provides a semi-automatic way for efficient annotation of medical image datasets.

## Segmentation model
We adopted Bayesian U-net as the segmentation model of our BAL framework.
A modified version based on [here](https://github.com/yuta-hi/pytorch_bayesian_unet/tree/master) is implemented in our work.
* Network architecture of our segmentation model, where uncertainty has been proven positively correlated with the quality of segmentation.
<p align="center">
  <img src="figures/segment_model.jpg" width="800">
</p>

```
@article{hiasa2019automated,
  title={Automated Muscle Segmentation from Clinical CT using Bayesian U-Net for Personalized Musculoskeletal Modeling},
  author={Hiasa, Yuta and Otake, Yoshito and Takao, Masaki and Ogawa, Takeshi and Sugano, Nobuhiko and Sato, Yoshinobu},
  journal={IEEE Transactions on Medical Imaging},
  year={2019},
  doi={10.1109/TMI.2019.2940555},
}
```

## Requirements
- Python 3
- CPU or NVIDIA GPU + CUDA CuDNN
- PyTorch 1.13

## Getting Started
### Installation
- Install PyTorch and dependencies from https://pytorch.org/
- Install remaining dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Examples
### Thyroid Segmentation
Binary segmentation of thyroid nodules on Ultrasonography. This example's dataset was contributed by T. Wunderling and can be downloaded from [here](https://opencas.webarchiv.kit.edu/?q=node/29).
```
@inproceedings{wunderling2017comparison,
  title={Comparison of thyroid segmentation techniques for 3D ultrasound},
  author={Wunderling, Tom and Golla, B and Poudel, Prabal and Arens, Christoph and Friebe, Michael and Hansen, Christian},
  booktitle={Medical Imaging 2017: Image Processing},
  volume={10133},
  pages={346--352},
  year={2017},
  organization={SPIE}
}
```
The dataset consists of 15186 ultrasound images from 16 patients,
split into 1:10:2:3 for the training set, unlabeled pool, validation set, and testing set, respectively.
```
python examples/us_thyroid_segmentation/preprocess.py # download the dataset and convert label format
bash run_BayesianAL_auto_US.sh # run the BAL framework on a Slurm + Singularity cluster
```
<p align="center">
  <img src="figures/thyroid_example.jpg" width="600">
</p>

> **Note on `run_BayesianAL_auto_US.sh`:** This script is configured for **Slurm + Singularity** clusters (edit `simg_path`, `project_dir`, and `node` before running). For a **single local GPU**, run the three steps directly (example for stage 1):
>
> ```bash
> EXP_DIR=./examples/us_thyroid_segmentation/preprocessed
> COMMON=volume/seed_0/4layer/simi_mi
>
> # 1. Train Bayesian U-Net
> python train_bcnn_w_valid.py \
>   --data_root ${EXP_DIR}/us_thyroid \
>   --train_patients ${EXP_DIR}/experiments/${COMMON}/id-list_trial-1_training-0.txt \
>   --valid_patients ${EXP_DIR}/experiments/${COMMON}/id-list_trial-1_validation-0.txt \
>   --model_save_dir ${EXP_DIR}/logs/${COMMON}/stage1_iter5000 \
>   --iteration 5000 --valid_freq 500 --n_classes 2 --loss_func focal --n_layers 4 --seed 0
>
> # 2. Predict on unlabeled pool ("databank")
> python test.py \
>   --data_root ${EXP_DIR}/us_thyroid \
>   --slice_list ${EXP_DIR}/experiments/${COMMON}/id-list_trial-1_databank-0.txt \
>   --pred_save_dir ${EXP_DIR}/results/${COMMON}/stage1_iter5000/databank \
>   --model_save_dir ${EXP_DIR}/logs/${COMMON}/stage1_iter5000 \
>   --n_layers 4 --n_classes 2
>
> # 3. Select new samples via hybrid representation-enhanced BAL
> python bayesian_al_methods_vol.py \
>   --stage 1 --mode databank --method simi_mi --exp volume --seed 0 --n_layers 4 \
>   --coef 0.5 --iteration 5000 --increment 1 --buffer_size 6 --n_classes 2 \
>   --image_root ${EXP_DIR}/us_thyroid \
>   --pred_save_root ${EXP_DIR}/results/${COMMON}/stage1_iter5000 \
>   --eval_save_root ${EXP_DIR}/eval/${COMMON} \
>   --txt_save_root ${EXP_DIR}/experiments/${COMMON}
> ```

## Performance
### T-1 weighted MRI dataset (5-class)
* Coronal views
<p align="center">
  <img src="figures/mr_dataset.jpg" width="600">
</p>
* DSC results of different acquisition rules on the MRI dataset.
<p align="center">
  <img src="figures/mr_4layer_dice_var_lineplot_ver2.jpg" width="600">
</p>

### CT dataset (23-class)
* Coronal views
<p align="center">
  <img src="figures/ct_dataset.jpg" width="600">
</p>
* DSC results of different acquisition rules on the CT dataset.
<p align="center">
  <img src="figures/ct_4layer_dice_var_lineplot_ver2.jpg" width="600">
</p>

### Ablation study
<p align="center">
  <img src="figures/table.png" width="500">
</p>

## Supplementary Material
- `ESM_2.zip` contains the paper's Electronic Supplementary Material with raw case-wise and volume-wise DSC/RAC evaluation spreadsheets (`raw_dsc_rac_data/`).

## Cite this work
```
@article{li2024hybrid,
  title={Hybrid representation-enhanced sampling for Bayesian active learning in musculoskeletal segmentation of lower extremities},
  author={Li, Ganping and Otake, Yoshito and Soufi, Mazen and Taniguchi, Masashi and Yagi, Masahide and Ichihashi, Noriaki and Uemura, Keisuke and Takao, Masaki and Sugano, Nobuhiko and Sato, Yoshinobu},
  journal={International Journal of Computer Assisted Radiology and Surgery},
  pages={1--10},
  year={2024},
  publisher={Springer},
  doi={10.1007/s11548-024-03065-7}
}
```

