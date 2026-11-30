# Experimental Environment

## 1. Local VS Code Environment

| Component               | Configuration      |
| ----------------------- | ------------------ |
| Operating system        | Windows            |
| Development environment | Visual Studio Code |
| Python                  | 3.12.10            |
| PyTorch                 | 2.11.0+cu128       |
| torchvision             | 0.26.0+cu128       |
| CUDA runtime            | 12.8               |
| GPU                     | NVIDIA T500        |
| Dedicated GPU memory    | 4 GB               |
| System RAM              | 16 GB              |

The local environment was used for dataset acquisition,
dataset preparation, integrity verification, partitioning
and computational feasibility assessment.

## 2. Google Colab Environment

| Component               | Configuration   |
| ----------------------- | --------------- |
| Development environment | Google Colab    |
| Python                  | 3.13            |
| PyTorch                 | 2.14.1+cu130    |
| torchvision             | 0.29.1+cu130    |
| CUDA runtime            | 13.0            |
| GPU                     | NVIDIA Tesla T4 |
| Reported GPU memory     | 14.56 GB        |

Google Colab was used for VGG16 model training,
classification evaluation and explainability experiments.

## 3. Dependency Installation

The general Python dependencies are listed in
requirements.txt.

PyTorch and torchvision should be installed using
compatible versions appropriate for the available
hardware and CUDA runtime.

Official PyTorch installation instructions:
https://pytorch.org/get-started/locally/

## 4. Reproducibility Considerations

- Random seed: 42.
- The original dataset Git commit is documented.
- Dataset partition manifests are provided.
- Original experimental outputs are retained.
- GPU operations may introduce numerical variability.
- Complete deterministic execution is not guaranteed.
- Google Colab hardware and software availability may change.
- The reorganised repository has not undergone a complete
  end-to-end execution test.

The documented configurations describe the original
experimental environments rather than mandatory
hardware requirements.
