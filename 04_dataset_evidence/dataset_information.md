# Dataset Information and Verification

## 1. Dataset Source

- **Dataset:** Brain Tumor Classification Dataset
- **Source:** Sartaj Bhuvaji
- **Repository:** https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet
- **Download date:** 26 November 2026
- **Git commit:** `3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79`
- **Image modality:** Brain MRI
- **Classification task:** Four-class image classification

## 2. Dataset Acquisition

The dataset was downloaded from the original GitHub repository using Git in the local VS Code environment.

```bash
git clone --depth 1 https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet.git
```

The original dataset contained 3,264 readable images.

| Original partition | Number of images |
| ------------------ | ---------------: |
| Training           |            2,870 |
| Testing            |              394 |
| **Total**          |        **3,264** |

## 3. Dataset Organisation

The dataset contains four classification categories:

| Class index | Class label      |
| ----------: | ---------------- |
|           0 | glioma_tumor     |
|           1 | meningioma_tumor |
|           2 | no_tumor         |
|           3 | pituitary_tumor  |

The dataset was organised into training and testing directories, with separate subdirectories for each class.

## 4. Duplicate Detection and Data Leakage Prevention

SHA256 hashing was applied to identify byte-identical image files.

The initial analysis identified:

- 166 exact duplicate groups.
- 64 duplicate groups shared between the original training and testing partitions.
- 83 training images involved in cross-partition duplication.
- 88 testing images involved in cross-partition duplication.

The 83 overlapping training images were excluded from the training pool while preserving the original testing partition.

Following this exclusion, no exact SHA256 hash overlap remained between the training pool and testing partition.

## 5. Training, Validation and Testing Partitions

The filtered training pool contained 2,787 images.

StratifiedGroupKFold was used to create training and validation partitions, grouping images by SHA256 hash to prevent exact duplicates from crossing partitions.

Configuration:

- Number of folds: 5
- Shuffle: True
- Random state: 42
- Selected fold: First fold

The final dataset distribution was:

| Class             |  Training | Validation | Testing |
| ----------------- | --------: | ---------: | ------: |
| Glioma tumour     |       660 |        166 |     100 |
| Meningioma tumour |       657 |        165 |     115 |
| No tumour         |       250 |         62 |     105 |
| Pituitary tumour  |       662 |        165 |      74 |
| **Total**         | **2,229** |    **558** | **394** |

Total retained images: **3,181**

Total excluded training images: **83**

## 6. Dataset Integrity Verification

The dataset split manifest records the image paths, class labels, partition assignments and SHA256 hashes used in the experiments.

The manifest is available in both implementation directories:

- [Local VS Code manifest](../01_local_vscode_dataset_preparation/dataset_split_manifest.csv)
- [Google Colab manifest](../02_google_colab_model_and_xai/dataset_split_manifest.csv)

The recorded SHA256 hashes showed no exact cross-partition overlap between the final training, validation and testing partitions.

## 7. Dataset Limitations

SHA256 hashing identifies byte-identical files but does not necessarily identify visually similar, resized, recompressed or otherwise modified images.

Patient-level independence could not be established because sufficient patient identifiers were unavailable.

Exact duplicates may remain within individual partitions.

Therefore, the absence of exact cross-partition hash overlap does not guarantee the complete absence of data leakage.

## 8. Dataset Availability

The original MRI images are not redistributed in this repository to avoid unnecessary duplication and potential redistribution restrictions.

The dataset can be obtained from the original source repository, subject to its applicable licensing and usage conditions.

The executed notebooks, dataset manifests and experimental outputs are provided as supporting evidence of dataset acquisition, preparation and evaluation.

This project is intended for academic research and educational purposes, not clinical diagnosis.
