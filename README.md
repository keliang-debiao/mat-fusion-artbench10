MAT-Fusion for ArtBench-10

This repository contains code, processed manifests, cross-validation split files, external-dataset manifests, configuration metadata, and a saved MAT-Fusion MLP checkpoint for fine-art painting style classification on ArtBench-10.

This README documents only the contents and intended use of the package. It does not report experimental scores or comparative results.

Project scope

The codebase supports the following components:

ArtBench-10 data preparation from the official Python batch format and an ImageFolder-style directory.

Stratified five-fold split generation.

Traditional machine-learning baselines for low-resolution images.

Low-resolution convolutional neural-network baselines.

ImageNet-pretrained image-classification baselines.

Frozen foundation-model feature extraction with timm or OpenCLIP encoders.

Multi-encoder visual feature fusion.

Metadata-assisted fusion using text derived from image filenames or external metadata fields.

Logistic-regression and multilayer-perceptron fusion classifiers.

Extended five-fold evaluation, calibration, robustness, statistical-testing, and explainability utilities.

External WikiArt-style dataset preparation and feature extraction.

CSV, JSON, Markdown, and figure-based report generation.

Repository structure

.
├── README.md
├── configs/
│   └── stage2_config.json
├── data/
│   └── processed/
│       ├── data_audit.json
│       ├── image_data_audit.json
│       ├── manifest.csv
│       ├── image_manifest.csv
│       ├── folds/
│       │   ├── fold_1.npz ... fold_5.npz
│       │   └── fold_assignments_long.csv
│       └── image_folds/
│           ├── fold_1.npz ... fold_5.npz
│           └── fold_assignments_long.csv
├── external/
│   ├── artificio_wikiart/
│   │   └── manifest.csv
│   └── huggan_wikiart/
│       └── manifest.csv
├── models/
│   └── stage3_mat_fusion_mlp_state.pt
└── src/
    ├── build_comprehensive_report.py
    ├── metrics.py
    ├── prepare_artbench.py
    ├── prepare_external_wikiart_sets.py
    ├── prepare_imagefolder.py
    ├── run_deep_cv.py
    ├── run_image_cv.py
    ├── run_mat_fusion_5fold.py
    ├── run_mat_fusion_5fold_extended.py
    ├── run_ml_baselines.py
    ├── run_relaxed_feature_fusion.py
    ├── run_relaxed_foundation_features.py
    ├── run_relaxed_metadata_assisted.py
    ├── run_stage3_matfusion_extension.py
    └── summarize_results.py

Included configuration and metadata

configs/stage2_config.json

Stores the Stage 2 experiment configuration, including:

Dataset name and task type.

Cross-validation protocol.

Random seed.

Registered baseline and main-model names.

Default optimizer, scheduler, batch-size, label-smoothing, mixed-precision, and normalization settings.

data/processed/data_audit.json

Contains an audit of the official 32×32 Python-batch representation of ArtBench-10, including image shape, data type, class order, class counts, source-split counts, and pixel-level summary metadata.

data/processed/image_data_audit.json

Contains an audit of the ImageFolder-style representation, including the detected root directory, class order, class counts, source-split counts, random seed, and number of folds.

Included manifests and split files

data/processed/manifest.csv

Manifest for the official Python-batch representation. Its columns are:

sample_id, source_split, batch_file, within_batch_index, label, class_name

data/processed/image_manifest.csv

Manifest for the ImageFolder-style representation. Its columns are:

sample_index, sample_id, path, source_split, class_name, label

data/processed/folds/

Contains five stratified fold files for the 32×32 representation. Each fold_*.npz stores:

train_idx, val_idx

The accompanying fold_assignments_long.csv records the sample identifier, fold number, and train/validation role.

data/processed/image_folds/

Contains the corresponding five stratified fold files for the ImageFolder-style representation. The fold arrays use manifest row indices.

External manifests

The package includes manifests for two WikiArt-derived sources:

external/artificio_wikiart/manifest.csv

external/huggan_wikiart/manifest.csv

These files store mapped ArtBench-10 labels together with available source fields such as image path, source style, artist, title, date, genre, and metadata text.

The external image files themselves are not included in this minimal archive.

Included model checkpoint

models/stage3_mat_fusion_mlp_state.pt contains a saved PyTorch checkpoint for the Stage 3 MAT-Fusion MLP. The checkpoint includes:

The model state dictionary.

Input feature dimensionality.

ArtBench-10 class order.

Random-seed metadata.

Training-selection metadata.

The corresponding MLP architecture is defined by FeatureMLP in src/run_mat_fusion_5fold_extended.py:

LayerNorm
→ Linear(input_dim, 1024)
→ GELU
→ Dropout(0.25)
→ Linear(1024, 10)

Example checkpoint loading:

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path("src").resolve()))
from run_mat_fusion_5fold_extended import FeatureMLP

checkpoint = torch.load(
    "models/stage3_mat_fusion_mlp_state.pt",
    map_location="cpu",
)

model = FeatureMLP(
    in_dim=checkpoint["input_dim"],
    n_classes=len(checkpoint["classes"]),
)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

The checkpoint expects fused features in the same ordering and preprocessing used by the feature-extraction and metadata-fusion scripts.

Source-code modules

Data preparation

src/prepare_artbench.py

Loads the official ArtBench-10 Python batch files, combines the train and test batches, writes a compressed image array, creates a sample manifest, generates stratified folds, and writes a data-audit JSON file.

Main arguments:

--batch-dir
--out-dir
--seed
--n-splits

src/prepare_imagefolder.py

Scans an ImageFolder-style directory, infers source split and class name from the directory structure, creates an image manifest, generates stratified folds, and writes an image-data audit.

Main arguments:

--root
--out-dir
--seed
--n-splits

src/prepare_external_wikiart_sets.py

Streams the Artificio/WikiArt and huggan/wikiart datasets through the Hugging Face datasets library, maps compatible source styles to the ArtBench-10 label space, saves selected images, and creates external manifests.

Main arguments:

--out-root
--per-class
--seed

Shared metrics

src/metrics.py

Provides reusable multiclass evaluation functions for:

Accuracy.

Macro F1.

Balanced accuracy.

Expected calibration error.

Multiclass Brier score.

Traditional baselines

src/run_ml_baselines.py

Runs five-fold traditional baselines on the 32×32 image array. The implemented model names are:

sgd_raw

logreg_pca

lightgbm_handcrafted

The script writes per-fold JSON files, prediction CSV files, fold summaries, and aggregated summary tables.

Low-resolution deep models

src/run_deep_cv.py

Runs five-fold training on the 32×32 image representation. Implemented model choices are:

cnn_tiny

resnet18_cifar

wrn16_2

msc_protonet

The module also defines data augmentation, inner monitoring splits, mixed-precision support, checkpoint saving, and fold-level prediction export.

ImageFolder deep models

src/run_image_cv.py

Runs five-fold training on images referenced by image_manifest.csv. Implemented model choices are:

resnet18_imagenet

efficientnet_b0_imagenet

convnext_tiny_imagenet

convnext_msproto

The script includes torchvision transforms, optional backbone freezing, inner monitoring, checkpoint saving, and fold-level prediction export.

Frozen foundation features

src/run_relaxed_foundation_features.py

Extracts frozen image features from either:

A timm model.

An OpenCLIP model.

The extracted features are cached in compressed NumPy files. The script also provides logistic-regression and MLP classifiers over the frozen features.

Main arguments include:

--manifest
--out-dir
--feature-model
--model-source
--openclip-pretrained
--batch-size
--workers
--amp
--reuse-cache

Visual feature fusion

src/run_relaxed_feature_fusion.py

Loads multiple frozen-feature caches, applies L2 normalization to each feature block, concatenates them, and fits logistic-regression and MLP fusion classifiers.

Metadata-assisted modeling

src/run_relaxed_metadata_assisted.py

Extracts text from image basenames, builds a character-level TF-IDF plus logistic-regression metadata branch, and optionally combines metadata probabilities with visual feature caches.

The metadata path is explicitly separated from image-only protocols in the code.

Five-fold MAT-Fusion

src/run_mat_fusion_5fold.py

Implements five-fold metadata-assisted visual fusion using:

Aligned frozen visual feature caches.

Cross-fitted filename-derived metadata probabilities.

L2-normalized visual features.

Logistic-regression fusion.

MLP fusion.

The script writes fold-specific searches, fold JSON files, and five-fold summary tables.

src/run_mat_fusion_5fold_extended.py

Extends the five-fold MAT-Fusion workflow with:

Multiple metadata classifier variants.

Visual-only and visual-plus-metadata model variants.

Logistic-regression and MLP classifiers.

Saved probability bundles.

Additional classification and calibration metrics.

Fold-level and aggregate CSV summaries.

Stage 3 extension

src/run_stage3_matfusion_extension.py

Provides the external-confirmation and analysis workflow. It includes utilities for:

Loading aligned main-dataset visual caches.

Extracting external features with frozen DINOv2, CLIP, SigLIP, and EVA02 encoders.

Cross-fitted metadata-probability generation.

Logistic-regression and MLP fusion training.

Temperature scaling.

Reliability-bin generation.

Per-class metrics.

Robustness perturbations.

Bootstrap comparisons and adjusted significance testing.

Metadata-term and failure-case exports.

Markdown report generation.

This script expects Stage 2 prediction files and visual feature caches that are not included in the minimal archive.

Result aggregation and report construction

src/summarize_results.py

Collects fold-level JSON files for selected model names and writes combined fold tables and aggregate summaries.

src/build_comprehensive_report.py

Builds a comprehensive Markdown report, CSV tables, figures, and a quality-check table from Stage 1, Stage 2, Stage 3, and environment files at predefined paths.

The source reports and generated experiment directories expected by this script are not included in the minimal archive.

Python dependencies

The scripts import the following main packages:

numpy
pandas
scipy
scikit-learn
torch
torchvision
Pillow
lightgbm
datasets
timm
open_clip_torch
matplotlib

A basic installation command is:

pip install numpy pandas scipy scikit-learn torch torchvision pillow \
  lightgbm datasets timm open_clip_torch matplotlib

GPU-enabled PyTorch should be installed using the build appropriate for the local CUDA environment.

Data prerequisites

The minimal archive does not contain:

The official ArtBench-10 Python batch files.

The ArtBench-10 ImageFolder image directory.

The external WikiArt image directories.

The generated artbench32.npz image array.

Frozen visual feature caches.

Stage 2 prediction bundles.

Generated experiment-result directories.

Generated reports and figures.

These artifacts must be downloaded, generated, or restored locally before running the corresponding scripts.

Path portability

Some included manifest and audit files were generated with absolute local paths. Before running the code on another computer, either:

Regenerate the manifests with prepare_imagefolder.py and prepare_external_wikiart_sets.py, or

Replace the path and root fields with valid paths on the new system.

The class order must remain consistent across manifests, cached features, prediction files, and the saved MLP checkpoint.

Typical preparation sequence

The following commands illustrate the intended order without including experiment outputs.

1. Prepare the official 32×32 batches

python src/prepare_artbench.py \
  --batch-dir /path/to/artbench-10-batches-py \
  --out-dir data/processed

2. Prepare an ImageFolder representation

python src/prepare_imagefolder.py \
  --root /path/to/artbench-10-imagefolder-split \
  --out-dir data/processed

3. Extract a frozen feature cache

python src/run_relaxed_foundation_features.py \
  --manifest data/processed/image_manifest.csv \
  --out-dir results_relaxed \
  --feature-model vit_small_patch14_dinov2.lvd142m \
  --model-source timm \
  --amp

4. Fuse multiple visual caches

python src/run_relaxed_feature_fusion.py \
  --caches results_relaxed/features_model_a.npz \
           results_relaxed/features_model_b.npz \
  --out-dir results_relaxed \
  --name visual_fusion

5. Run metadata-assisted five-fold fusion

python src/run_mat_fusion_5fold_extended.py \
  --manifest data/processed/image_manifest.csv \
  --folds-dir data/processed/image_folds \
  --visual-caches results_relaxed/features_model_a.npz \
                  results_relaxed/features_model_b.npz \
  --out-dir results_matfusion_5fold_extended

6. Prepare external manifests

python src/prepare_external_wikiart_sets.py \
  --out-root external \
  --per-class 100

7. Run the Stage 3 extension

python src/run_stage3_matfusion_extension.py \
  --root . \
  --out-dir results_stage3_matfusion \
  --amp

Reproducibility notes

The preparation and training scripts expose explicit random-seed arguments.

Five-fold split arrays are included for both supported ArtBench-10 representations.

The code uses separate inner monitoring subsets where model or hyperparameter selection is required.

Feature-cache alignment is checked through labels and manifest indices.

The ArtBench-10 class order is stored in audit files and in the saved checkpoint.

License and third-party assets

No standalone license file is included in this archive. Users should review the licenses and terms associated with:

ArtBench-10.

The two WikiArt-derived datasets.

Pretrained torchvision, timm, and OpenCLIP model weights.

Any generated or redistributed image files.
