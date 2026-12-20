# Reproducibility Environment

## Recorded execution environment

This environment was recorded during the reconstruction and evaluation
of DeformableFusion on 19 December 2026.

| Component | Version / Configuration |
|---|---|
| Operating system | Linux x86_64, glibc 2.39 |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA runtime | 13.0 |
| GPU | NVIDIA Tesla T4 |
| NumPy | 2.4.6 |
| SciPy | 1.16.3 |
| Pandas | 2.2.3 |
| Transformers | 5.24.1 |
| Pillow | 13.0.0 |
| Safetensors | 0.8.0 |
| h5py | 3.14.0 |
| Matplotlib | 3.10.0 |
| pytest | 9.2.0 |
| tqdm | 4.67.3 |

## Core research dependencies

The main implementation uses:

- PyTorch and Torchvision for DINOv2 feature extraction.
- Transformers for loading the pretrained DINOv2 model.
- NumPy for feature, correspondence and geometry operations.
- SciPy for numerical and scientific utilities.
- Pillow for image handling.

Pandas is used for evaluation-result analysis. Pytest is used for
the test suite. Matplotlib and tqdm support analysis and notebook
workflows.

## Feature extraction

The visual backbone is the pretrained model:

`facebook/dinov2-small`

Extracted features are cached at:

`data/EPFL/dinov2_features_32x24/`

Each frame has a 32 x 24 feature grid with 384-dimensional descriptors.
The feature cache avoids requiring repeated model inference during
subsequent correspondence evaluation.

## Hardware and execution notes

The recorded evaluation environment used an NVIDIA Tesla T4 GPU
with CUDA 13.0 available through PyTorch.

GPU availability is relevant to feature extraction. The correspondence
and geometric evaluation stages also use NumPy-based CPU operations.

Different hardware, library versions, numerical backends or random
number implementations may produce small numerical differences.

## Reproducibility considerations

- The EPFL Kinect T-shirt dataset must be obtained separately.
- The pretrained DINOv2 model must be available to the Transformers
  loading workflow unless cached model files are supplied.
- The reconstructed geometry cache uses XYZ values sampled at
  32 x 24 feature-grid locations.
- The reconstructed cache is not claimed to be byte-for-byte identical
  to the original lost cache.
- RANSAC uses a recorded random seed of 42 in the evaluation pipeline.
- The held-out temporal evaluation uses frames 158–313 from the same
  sequence, with frame 1 as the common source.
- The recorded environment describes this reconstruction run and is
  not a claim about the environment used for earlier historical results.

## Version pinning

The versions above document the observed execution environment.
They are not yet a fully tested portable installation specification.
A clean environment should be validated before these versions are
treated as a universally compatible installation lockfile.
