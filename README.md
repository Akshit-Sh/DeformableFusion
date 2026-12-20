# DeformableFusion

**Transformer-Based Visual Correspondence and 3D Geometric Verification for Deformable Objects**

DeformableFusion investigates visual correspondence across different deformation states of an object using frozen DINOv2 visual representations and depth-derived 3D geometric verification.

## Research question

Can transformer-based visual representations, combined with 3D geometric consistency, improve correspondence estimation across deformable object observations?

## Current scope

- Frozen DINOv2 visual feature extraction.
- Bilinear descriptor sampling at reference image coordinates.
- Forward and reverse nearest-neighbour matching.
- Mutual correspondence filtering.
- Similarity-margin confidence ranking.
- Depth-derived 3D point sampling.
- Global rigid geometric verification using Kabsch and RANSAC.
- Exploratory local leave-one-out geometric verification.
- Evaluation across 312 source-to-target frame pairs.

This is a research study of visual correspondence and geometric verification. It is not a complete 6D pose estimation, grasping, manipulation, or physical robot deployment system.

## Dataset

EPFL Kinect T-shirt sequence:
- 313 RGB frames.
- 313 corresponding XYZ maps.
- 312 source-to-target correspondence files.
- All evaluated pairs use frame 1 as the source.

The supplied correspondence tracks are SIFT-derived dataset references, not independent manually annotated ground truth. This limitation must be considered when interpreting evaluation results.

## Main recorded findings

The following table preserves previously recorded historical results. These values are distinct from the reconstructed implementation results documented in `docs/EXPERIMENTAL_RESULTS.md`.

| Method | Coverage | PCK@10 |
|---|---:|---:|
| Bilinear DINOv2 baseline | 100.00% | 35.25% |
| Exact symmetric mutual matching | 17.92% | 53.14% |
| RANSAC geometric filtering, 6 mm | 4.36% | 75.32% |

PCK@10 denotes the percentage of evaluated correspondences with target-image error below 10 pixels.

The geometric filter improves accuracy among retained matches but substantially reduces coverage.
Historical unit note: the 6 mm label is preserved from earlier experimental records. The unit has not been independently verified against the recovered XYZ maps. Reconstructed experiments report thresholds in XYZ coordinate units.


## Repository structure

```text
DeformableFusion/
├── src/deformablefusion/
│   ├── matching.py
│   └── geometry.py
├── tests/
├── pytest.ini
├── docs/
├── scripts/
├── notebooks/
├── data/
└── outputs/
```

## Run tests

```bash
pip install numpy pytest
pytest -v
```

Pytest configuration is provided in `pytest.ini`, which adds `src/` to the import path.

The reconstructed test suite currently contains eight passing tests.

## Research limitations

- All 312 evaluated pairs use frame 1 as the source.
- Dataset-provided SIFT tracks are not independent ground truth.
- DINOv2 features are frozen; no multimodal model training is performed.
- Surface-normal and local shape descriptor experiments did not demonstrate reliable standalone correspondence.
- RANSAC assumes a single rigid transformation, which is an approximation for deformable cloth.
- The recorded held-out evaluation uses a temporal split within the same sequence, not an external dataset.

## Status

The current research prototype has been implemented, documented, and validated with an eight-test automated test suite.

The repository includes reconstructed visual correspondence and geometric verification pipelines, confidence-aware selection experiments, held-out evaluation, paired statistical analysis, and exploratory local geometric verification.

Historical results are distinguished from reconstructed experiments. The current evaluation is limited to one deformable-object sequence and does not establish cross-dataset generalisation. Further validation on independent sequences is required.


## Exploratory local geometric verification

A local leave-one-out verification method was evaluated alongside global RANSAC.

The method estimates a local rigid transformation from the 16 nearest source-frame
3D neighbours, excluding the candidate being tested. A candidate is retained when
its predicted target-point residual is below 8 XYZ coordinate units.

Parameters were selected on the validation block and frozen before evaluation
on held-out frames 158–313.

| Held-out metric | Global RANSAC | Local verification |
|---|---:|---:|
| Coverage | 3.917% | 3.223% |
| Pooled PCK@10 | 74.220% | 75.166% |
| Mean error | 11.991 px | 11.424 px |

The local method showed a modest improvement in pooled PCK@10 and mean error,
while retaining fewer correspondences. Paired statistical analysis did not
establish a statistically significant improvement. This result is exploratory
and does not establish local verification as a replacement for global RANSAC.

See `docs/EXPERIMENTAL_RESULTS.md` for the full analysis,
`docs/METHODOLOGY.md` for the method description, and
`docs/ENVIRONMENT.md` for the recorded reconstruction environment.
