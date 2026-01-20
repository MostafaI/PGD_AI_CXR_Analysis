# PGD_AI_CXR_Analysis

This repository contains code and analysis notebooks for AI-based chest radiograph (CXR) assessment of **Primary Graft Dysfunction (PGD)** following lung transplantation.

The project focuses on automated lung segmentation, AI-driven infiltrate detection, latent feature exploration, and survival analysis using post-operative CXRs.

## Contents

- `Prepare_dataset.ipynb`  
  Dataset preparation and preprocessing for transplant CXRs.

- `DenseNet_Models.ipynb`  
  Training and evaluation of DenseNet-121 models (CheXpert-based and transplant-specific).

- `Model_inference.ipynb`  
  Model inference and score generation on transplant CXRs.

- `Feature_Extraction.ipynb`  
  Latent feature extraction and PCA-based visualization (DenseNet, DINOv2).

- `Generate_Figures.ipynb`  
  Figure generation for manuscript and supplementary material.

- `Survival_analysis.ipynb`  
  Kaplan–Meier and Cox proportional hazards analyses.

- `datasets.py`  
  Dataset loading utilities.

- `segmentation.py`, `segmentation_utils.py`  
  Lung segmentation models and helpers.

- `utils.py`, `imports.py`  
  General utility functions and shared imports.

## Notes

- This repository does **not** include raw clinical data or PHI.
- Paths to local datasets must be configured by the user.
- Code is intended for research and reproducibility purposes.

## Citation

If you use this code, please cite the associated manuscript:
*Towards Standardizing Chest Radiograph Analysis After Lung Transplantation*.
