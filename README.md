# ChemSpec Variational Inference

This repository contains a suite of probabilistic models for estimating chemical source compositions from air pollution spectral data using variational inference. These models were developed as part of the **"Variational inference for cost-effective monitoring of particulate matter air pollution"** project.

## Overview

Each subfolder in this repository corresponds to a **variant** of the core Mean Field Variational Inference (MFVI) model. While the structure is consistent across folders and not many things change, the specific modeling choices may differ and files are duplicated for easier meeting purposes and cleaner individual scripts.

Typical folder contents:
- `MeanField.py`: Defines the generative model and variational guide for the chosen variant.
- `trainModel.py` or `train*.py`: The training script for this variant.
- `test_predict_mg.py`: Script to evaluate prediction performance for chemical source compositions (`g`).
- `test_profiles_y.py`: Script to evaluate spectral reconstruction (`y`) using the decoder.

### Model Variant Folders

Some of the folders included in the repository:
- `svi/`: Baseline variational inference model. Here we also have in `params_final.py` the SVI1 and SVI2 model which corresponds to our original simple svi using the original subspecies to species mapping (A) with learned profiles (1) and fixed profiles (2)
- `svi_Anew/`: Includes SVI3,4,5,6 models. 3 is the same as 2 but now having a new A matrix. 4 has unsupervised NO3. 5 includes now Lab data for the training. 6 Includes lab data and also has NO3 not included in the training.
- `svi_onlyLab/`: Includes lab-sample integration via chemical-to-subspecies mappings and uses only Lab data for training.
- `svi_spikeSlab/`: Uses a spike-and-slab prior for sparsity in the factor loadings.
- `svi_spline/`: Includes spline-based expansions in the latent structure.
- `svi_spline_spikeslab/`: Combines splines with spike-and-slab priors.
- `svi_clustered/`: Uses a clustered prior for latent variables or grouped sources.

These folders often contain duplicate or slightly modified versions of the same core files for convenience and reproducibility, allowing different modeling approaches to be tested in isolation.

## Data

All required datasets are available via the following OneDrive link:

 **[onedriveLink]**

The datasets include:
- Spectral measurements and chemical source data.
- Lab-derived organic compound measurements.
- Mapping matrices such as `A_new.csv` and `A_organics.csv` for translating between chemical domains and subspecies.

## Setup

To install dependencies:

```bash
pip install -r requirements.txt
