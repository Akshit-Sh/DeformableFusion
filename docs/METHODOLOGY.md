# Methodology

## 1. Research objective

This project studies visual correspondence across deformation states of a deformable object. The objective is to investigate whether transformer-based visual descriptors can identify corresponding surface regions and whether depth-derived 3D geometric consistency can improve the reliability of those correspondences.

The work is adjacent to multimodal perception and 3D scene understanding. It does not implement a complete robot pose-estimation or manipulation system.

## 2. Dataset

The experiments use the EPFL Kinect T-shirt sequence.

Recorded dataset structure:
- 313 RGB images, each 640 × 480 pixels.
- 313 corresponding XYZ maps.
- 312 source-to-target correspondence files.
- Frame 1 is the source for every evaluated pair.
- Target frames range from frame 2 to frame 313.

The correspondence files contain SIFT-derived tracks and confidence information. They are treated as dataset-provided reference correspondences, not independent manually annotated ground truth.

## 3. Visual representation

A frozen `facebook/dinov2-small` model was used to extract visual patch descriptors.

Recorded preprocessing:
- Input image resolution: 448 × 336.
- Aspect ratio: 4:3.
- Patch grid: 32 × 24.
- Number of patch descriptors per image: 768.
- Descriptor dimension: 384.
- Descriptor arrays: float32 and L2-normalized.

No model fine-tuning was performed.

## 4. Source descriptor interpolation

For each source reference coordinate, the corresponding descriptor is estimated by bilinear interpolation among neighbouring patch descriptors.

The interpolated descriptor is L2-normalized before similarity computation.

## 5. Exact symmetric matching

For each source query descriptor:

1. Compute cosine similarity against all target patch descriptors.
2. Select the highest-scoring target patch.
3. Compute the reverse nearest-neighbour assignment from each target patch to the source query set.
4. Retain a correspondence only when the forward and reverse assignments agree.
5. Estimate a sub-patch target location using parabolic peak refinement.

The similarity margin is defined as the difference between the highest and second-highest similarity scores.

It is used to rank correspondences. It is not a calibrated probability.

## 6. Confidence filtering

Correspondences are ranked by similarity margin.

Four retention levels were investigated:
- 100% of mutual matches.
- Top 75%.
- Top 50%.
- Top 25%.

The quantile selection was performed separately for each pair. Consequently, these are per-pair ranking thresholds, not a single globally calibrated confidence threshold.

## 7. 3D geometry

XYZ maps were sampled using the image-to-feature-grid mapping.

For candidate source and target correspondences, the associated 3D points were retrieved from their respective depth-derived XYZ maps.

A rigid transformation was estimated using the Kabsch algorithm. RANSAC repeatedly sampled three correspondences, estimated a candidate transformation and retained points whose 3D residual was below the selected threshold.

The historical threshold sensitivity study investigated nominal thresholds of 4, 6, 8, 10, 12 and 16 mm.

A 6 mm-labelled threshold was selected using validation PCK@10 on the earlier temporal block.

These millimetre labels are preserved from the earlier experimental record. The original coordinate unit has not been independently verified against the recovered XYZ maps. Thresholds in the reconstructed implementation are therefore reported in XYZ coordinate units.

This rigid transformation is an approximate geometric consistency model. It does not explicitly model nonrigid cloth deformation.

## 8. Evaluation

Image correspondence error is the Euclidean pixel distance between the predicted target coordinate and the dataset-provided target reference coordinate.

Metrics:
- Coverage: retained correspondences divided by reference tracks.
- Mean and median pixel error.
- PCK@5, PCK@10 and PCK@20: percentage of retained correspondences below the respective pixel-error thresholds.

Geometry evaluation additionally considers 3D residuals and RANSAC inlier ratios.

## 9. Evaluation split and limitations

The complete recorded evaluation contains 312 pairs, all with frame 1 as the source.

A chronological target-frame split was also investigated:
- Validation targets: frames 2–157.
- Held-out temporal block: frames 158–313.

This is not an independent source-frame or external-dataset test. Full-sequence results and threshold sensitivity were also examined during the exploratory study, so the later temporal block should not be described as a completely untouched test set.

The reference tracks are SIFT-derived and may contain annotation or tracking errors. Results measure agreement with those dataset tracks, not absolute physical correspondence accuracy.


## 10. Local leave-one-out geometric verification

### 10.1 Motivation

Global RANSAC estimates one rigid transformation across the candidate 3D correspondences. For deformable objects, this assumption may be restrictive because different surface regions can undergo different motions.

A local leave-one-out geometric verification method was investigated as an alternative to global rigid verification.

### 10.2 Neighbourhood construction

For each valid 3D candidate correspondence, the 16 nearest neighbours are selected using Euclidean distance in source-frame XYZ space. The candidate itself is excluded from its neighbourhood.

### 10.3 Local transformation estimation

A rigid transformation is estimated from the neighbouring source and target 3D points using the Kabsch algorithm.

The estimated transformation is applied to the excluded source point. Its residual is calculated as the Euclidean distance between the predicted and observed target 3D coordinates.

The candidate is accepted when this residual is below 8 XYZ coordinate units.

### 10.4 Parameter selection and evaluation

The neighbourhood size (k = 16) and residual threshold (8 XYZ coordinate units) were selected using the validation block and frozen before the full held-out evaluation on frames 158–313.

Global RANSAC with a 6.0 XYZ coordinate-unit threshold, 2,000 iterations and random seed 42 was retained as the comparison baseline.

### 10.5 Scope and limitations

The method tests local geometric consistency. It does not explicitly estimate a non-rigid deformation field.

Its local rigid-neighbourhood assumption remains an approximation. The use of a coarse 32 × 24 geometry grid also limits spatial precision.

The experiment was conducted on one EPFL Kinect T-shirt sequence, with frame 1 as the common source. Results are therefore exploratory and do not establish generalisation across objects or datasets.
