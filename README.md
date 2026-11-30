# Brain MRI Classification and Explainability

## WQF7009 – Explainable AI | Assignment 2

Universiti Malaya (UM)  
Master of Artificial Intelligence  
Academic Session 2026/2027

## 1. Project Overview

This project investigates the application of Explainable
Artificial Intelligence (XAI) to brain MRI classification
using a fine-tuned VGG16 convolutional neural network.

The project implements and evaluates:

- Layer-wise Relevance Propagation (LRP)
- Enhanced LRP with the bounded-input ZBox rule
- Gradient-weighted Class Activation Mapping (Grad-CAM)

The explanations are evaluated through qualitative
visualisation, relevance conservation, spatial agreement,
deletion-based faithfulness and clinical interpretation.

## 2. Project Objectives

- Acquire and organise a four-class brain MRI dataset.
- Identify and mitigate exact duplicate data leakage.
- Train and evaluate a VGG16 classification model.
- Generate LRP, LRP-ZBox and Grad-CAM explanations.
- Compare explanations for correct and incorrect predictions.
- Evaluate explanation agreement and faithfulness.
- Communicate model predictions and limitations to clinical
  and non-technical stakeholders.

## 3. Repository Structure

```text
brain-mri-xai/
├── 01_local_vscode_dataset_preparation/
├── 02_google_colab_model_and_xai/
├── 03_experimental_outputs/
│   ├── figures/
│   └── results/
├── 04_dataset_evidence/
├── .gitignore
├── requirements.txt
└── README.md
```

| Directory                           | Description                                                                                                       |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 01_local_vscode_dataset_preparation | Dataset acquisition, exploration, duplicate analysis, partitioning and local computational feasibility assessment |
| 02_google_colab_model_and_xai       | Model training, classification evaluation and XAI experiments                                                     |
| 03_experimental_outputs             | Experimental CSV files, numerical explanation maps and generated figures                                          |
| 04_dataset_evidence                 | Dataset documentation and verification screenshots                                                                |

## 4. Dataset

The project uses the Brain Tumor Classification Dataset
provided by Sartaj Bhuvaji.

Original repository:
https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet

Dataset commit:

`3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79`

The dataset contains four classification categories:

- Glioma tumour
- Meningioma tumour
- No tumour
- Pituitary tumour

### Dataset Distribution

| Partition                | Images |
| ------------------------ | -----: |
| Original training        |  2,870 |
| Original testing         |    394 |
| Original total           |  3,264 |
| Excluded training images |     83 |
| Final training           |  2,229 |
| Final validation         |    558 |
| Final testing            |    394 |
| Final retained total     |  3,181 |

SHA256 hashing was used to identify byte-identical images
and prevent exact duplicate overlap across partitions.

The original test partition was preserved.

Further details are available in
[Dataset Information and Verification](04_dataset_evidence/dataset_information.md).

## 5. Model Architecture

- Architecture: VGG16
- Initial weights: ImageNet pretrained
- Input dimensions: 255 × 255 × 3
- Output classes: 4
- Optimiser: Adam
- Learning rate: 0.00001
- Loss function: Cross-Entropy Loss
- Batch size: 32
- Training epochs: 10
- Random seed: 42

Model training and XAI experiments were conducted using
a Google Colab NVIDIA Tesla T4 GPU.

## 6. Classification Results

| Metric                   | Result |
| ------------------------ | -----: |
| Final training accuracy  | 98.43% |
| Best validation accuracy | 93.91% |
| Held-out test accuracy   | 71.07% |
| Macro precision          | 77.57% |
| Macro recall             | 70.14% |
| Macro F1-score           | 69.69% |
| Weighted F1-score        | 69.04% |
| Correct predictions      |    280 |
| Incorrect predictions    |    114 |

### Training and Validation Accuracy

![Training and Validation Accuracy](03_experimental_outputs/figures/training_validation_accuracy.png)

### Confusion Matrix

![Confusion Matrix](03_experimental_outputs/figures/confusion_matrix.png)

## 7. Explainability Methods

### 7.1 Layer-wise Relevance Propagation

LRP propagates the selected model output backwards through
the network to estimate signed input-level relevance.

### 7.2 Enhanced LRP-ZBox

The enhanced implementation introduces a bounded-input
ZBox propagation rule at the first convolutional layer.

Layer-wise diagnostics are used to investigate relevance
conservation and identify relevance absorption.

### 7.3 Grad-CAM

Grad-CAM uses gradients and convolutional feature maps
to generate class-discriminative spatial activation maps.

The final convolutional layer of VGG16 is used as the
target layer.

## 8. Explainability Evaluation

Eight selected test cases were investigated:

- Four correctly classified cases.
- Four incorrectly classified cases.

The evaluation includes:

- Qualitative explanation comparison.
- Relevance conservation analysis.
- Layer-wise relevance diagnostics.
- Grad-CAM quantitative analysis.
- Pearson and Spearman correlations.
- Intersection over Union (IoU).
- Dice coefficient.
- Deletion-based faithfulness evaluation.

### Relevance Conservation

| Method            | Mean relevance retention |
| ----------------- | -----------------------: |
| Original LRP      |                   14.03% |
| Enhanced LRP-ZBox |                   14.65% |

### Spatial Agreement

| Metric               | Mean value |
| -------------------- | ---------: |
| Pearson correlation  |     0.0312 |
| Spearman correlation |     0.0034 |
| IoU                  |     0.0632 |
| Dice coefficient     |     0.1171 |

### Deletion-Based Faithfulness

| Method          | Mean MRF deletion AUC |
| --------------- | --------------------: |
| LRP-ZBox        |                0.5920 |
| Grad-CAM        |                0.3398 |
| Random baseline |                0.3846 |

Lower deletion AUC indicates stronger faithfulness under
the selected perturbation protocol.

Grad-CAM demonstrated stronger average deletion-based
faithfulness, although neither explanation method was
consistently superior across all selected cases.

## 9. Execution Workflow

### Stage 1: Local VS Code

1. Clone or download this GitHub repository.
2. Open the `01_local_vscode_dataset_preparation` folder
   in VS Code.
3. Configure a Python environment with the required
   dependencies.
4. Open `XAI_Assignment_2.ipynb`.
5. Select the appropriate Python kernel.
6. Execute the notebook cells sequentially.

The notebook covers:

- Dataset acquisition and verification.
- Dataset exploration and folder organisation.
- Duplicate detection and leakage mitigation.
- Training and validation partitioning.
- Dataset manifest generation.
- Local computational feasibility assessment.

[Open Local VS Code Notebook](01_local_vscode_dataset_preparation/XAI_Assignment_2.ipynb)

### Stage 2: Google Colab

1. Download `XAI_Assignment_2_Experiment.ipynb` from
   the `02_google_colab_model_and_xai` folder.
2. Open the notebook in Google Colab.
3. Select Runtime > Change runtime type.
4. Select a GPU hardware accelerator.
5. Execute the notebook cells sequentially.
6. When prompted to upload supporting files, upload:
   - `dataset_split_manifest.csv`
   - `06_brain_mri_model.py`

Both files are available in the
`02_google_colab_model_and_xai` directory.

The remaining XAI modules are automatically generated
by the notebook during execution:

- `07_lrp.py`
- `07_lrp_diagnostics.py`
- `07_lrp_zbox.py`
- `08_gradcam.py`

Separate copies of these modules are also provided
for source code inspection.

[Open Google Colab Experiment Notebook](02_google_colab_model_and_xai/XAI_Assignment_2_Experiment.ipynb)

### Runtime Output Locations

| Output               | Google Colab runtime location              |
| -------------------- | ------------------------------------------ |
| Dataset              | `/content/xai-series/data/brain_mri/`      |
| Model checkpoints    | `/content/xai-series/outputs/checkpoints/` |
| Experimental results | `/content/xai-series/outputs/results/`     |
| Generated figures    | `/content/xai-series/outputs/figures/`     |

The original experimental results and figures are
archived in the `03_experimental_outputs` directory
of this GitHub repository.

### Reproducibility Notes

The notebooks retain their original experimental
outputs as supporting evidence.

Sensitive local directory information has been
redacted from selected saved notebook outputs.

Minor path portability adjustments have been made
to the local notebook for repository distribution.

The reorganised repository has undergone static
path and configuration review. A complete
end-to-end rerun has not been performed following
repository reorganisation.

Exact numerical reproduction may vary depending
on hardware, software versions and GPU operations.

For the original hardware and software configurations,
refer to (ENVIRONMENT.md).

## 10. Experimental Evidence

The repository provides:

- Executed Jupyter notebooks.
- Python source modules.
- Dataset split manifests.
- Classification metrics.
- Training history.
- Individual test predictions.
- Numerical explanation maps.
- Relevance conservation diagnostics.
- Spatial agreement results.
- Deletion curves and AUC results.
- Generated explanation visualisations.
- Dataset verification screenshots.

## 11. Limitations

- The model demonstrates a validation-to-test
  generalisation gap.
- Overall LRP relevance conservation remains limited.
- Exact duplicate detection does not establish
  patient-level independence.
- Explanation evaluation uses eight selected cases
  rather than the entire test dataset.
- No expert-annotated tumour segmentation masks
  were used to validate explanation localisation.
- Softmax scores are not calibrated clinical
  probabilities.
- Deletion-based evaluation may introduce
  out-of-distribution image perturbations.

## 12. Dataset and Model Availability

The original MRI dataset is not redistributed in this
repository. It can be obtained from the original source.

The trained VGG16 checkpoint is excluded from standard
GitHub storage due to its file size.

The checkpoint can be regenerated using the training
notebook, subject to the documented environment and
execution requirements.

## 13. Acknowledgements

- Sartaj Bhuvaji – Brain Tumor Classification Dataset.
- WQF7009 lecturer-provided LRP implementation.
- Bach et al. (2015) – Layer-wise Relevance Propagation.
- Selvaraju et al. (2017) – Grad-CAM.
- Simonyan and Zisserman (2014) – VGG architecture.
- Kingma and Ba (2014) – Adam optimiser.
- Petsiuk et al. (2018) – Deletion-based evaluation.

## 14. Disclaimer

This project was developed for academic and educational
purposes as part of the WQF7009 Explainable AI assignment.

The classification model and generated explanations are
not clinically validated and must not be used as a
substitute for professional medical diagnosis.
