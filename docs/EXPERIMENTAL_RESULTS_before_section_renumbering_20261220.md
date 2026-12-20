# Experimental Results

## 1. Evaluation context

DeformableFusion evaluates transformer-based visual correspondence and
3D geometric verification on the EPFL Kinect T-shirt sequence.

The sequence contains 313 RGB frames and corresponding XYZ maps. The
evaluation uses 312 source-to-target pairs, with frame 1 as the common
source and frames 2–313 as targets.

Reference correspondences are dataset-provided SIFT-derived tracks.
They are not independent manually annotated ground truth.

The visual feature extractor is frozen DINOv2-Small. Features are
represented on a 32 x 24 grid, with 384-dimensional descriptors.
No model fine-tuning is performed in these experiments.

The reconstructed evaluation pipeline uses symmetric mutual visual
matching, 3D point retrieval from cached XYZ maps, and Kabsch/RANSAC
geometric verification. The RANSAC configuration uses a 6.0-unit
inlier threshold, 2,000 iterations, and a fixed random seed.

## 2. Visual correspondence

### 2.1 Full-sequence baseline comparison

| Method | Coverage (%) | Mean error (px) | Mean pair median (px) | PCK@5 (%) | PCK@10 (%) | PCK@20 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Bilinear DINOv2 baseline | 100.000 | 22.087 | 14.006 | 12.045 | 35.246 | 64.823 |
| Exact symmetric mutual | 17.919 | 17.482 | 9.607 | 20.574 | 53.141 | 80.210 |

Mutual matching substantially reduces coverage while improving
correspondence accuracy among retained matches.

### 2.2 Confidence-filtering results

| Retained fraction | Coverage (%) | Mean error (px) | Mean pair median (px) | PCK@5 (%) | PCK@10 (%) | PCK@20 (%) |
|---|---:|---:|---:|---:|---:|---:|
| 25% | 4.568 | 14.407 | 7.752 | 27.315 | 67.500 | 90.305 |
| 50% | 9.018 | 15.513 | 8.380 | 24.837 | 61.869 | 86.944 |
| 75% | 13.411 | 16.444 | 9.000 | 22.516 | 57.176 | 83.560 |
| 100% | 17.919 | 17.482 | 9.607 | 20.574 | 53.141 | 80.210 |

Confidence filtering produces an accuracy-coverage trade-off.
The top-25% selection achieves the highest recorded PCK values but
retains only a small fraction of the original reference tracks.
The top-50% selection provides a less selective operating point.
Neither threshold is established as universally optimal.

### 2.3 Confidence-margin-based correspondence selection

#### Objective

This experiment evaluates whether the difference between the best and
second-best target-patch similarity scores provides a useful confidence
signal for ranking mutual visual correspondences.

For each query, the similarity margin is defined as:

\[
m = s_1 - s_2
\]

where \(s_1\) and \(s_2\) are the highest and second-highest target-patch
cosine similarity scores, respectively. A larger margin indicates a
more distinct best match relative to the competing alternative.

The experiment compares margin ranking against maximum cosine similarity
ranking and random selection at matched per-frame retention.

#### Protocol

The existing DINOv2 feature cache and mutual-matching implementation
were used without modification. Confidence values and pixel errors were
exported for individual mutual correspondences.

The 312-frame sequence was divided into two temporal blocks:

- Validation: target frames 2–157, with 24 evenly spaced evaluation frames.
- Held-out: target frames 158–313, evaluated across all 156 frames.

The top-25% margin-selection rule was evaluated on the validation block
and then frozen before the held-out evaluation. Selection was performed
independently within each frame, retaining
\(\lceil 0.25N_f \rceil\) matches for a frame containing \(N_f\)
mutual correspondences.

The reference pixel locations are derived from the dataset's SIFT
correspondence tracks. They are not independent manually annotated
ground truth.

#### Validation results

The validation export contained 2,021 mutual correspondences across
24 frames.

| Selection strategy | Matches | Mean error (px) | PCK@10 (%) | PCK@20 (%) |
|---|---:|---:|---:|---:|
| All mutual matches | 2,021 | 15.909 | 56.804 | 81.000 |
| Top 25% by margin | 516 | 11.557 | 74.612 | 92.248 |
| Top 25% by similarity | 516 | 16.850 | 50.388 | 75.194 |
| Random, matched per-frame count (10,000-trial mean) | 516 | 15.951 | 56.684 | 80.894 |

The equal-count random control used 10,000 random selections, sampling
without replacement within each frame. Its empirical 95% intervals were:

- PCK@10: 53.101–60.271%.
- Mean error: 13.972–18.100 px.

The margin-selected result exceeded every random trial on both PCK@10
and mean error. The plus-one empirical random-null p-value was
\(1/10001 \approx 0.0001\) for each metric.

Raw cosine similarity ranking did not provide the same benefit.
The margin ranking improved validation PCK@10 by 24.224 percentage
points over similarity ranking at the same retained correspondence count.

#### Held-out results

The frozen top-25% margin rule was evaluated on all 156 held-out frames.
The export contained 11,700 mutual correspondences.

| Selection strategy | Matches | Coverage (%) | Mean error (px) | PCK@10 (%) | PCK@20 (%) |
|---|---:|---:|---:|---:|---:|
| All mutual matches | 11,700 | 100.00 | 17.765 | 52.632 | 79.991 |
| Top 25% by margin | 2,982 | 25.49 | 13.907 | 66.499 | 90.074 |
| Top 25% by similarity | 2,982 | 25.49 | 18.337 | 44.668 | 73.508 |

The margin-based selection improved pooled held-out PCK@10 by
13.867 percentage points relative to all mutual matches and reduced
mean pixel error by 3.858 px.

At identical retained counts, margin ranking improved PCK@10 by
21.831 percentage points relative to maximum-similarity ranking.

The retained coverage is 25.49%, rather than exactly 25%, because
the per-frame selection count uses the ceiling operation.

#### Frame-level analysis

Paired frame-level comparisons were performed across the 156 held-out
frames. Bootstrap confidence intervals were calculated for the mean
frame-level improvements.

| Comparison | Mean PCK@10 gain (pp) | 95% bootstrap CI (pp) | Mean error reduction (px) | 95% bootstrap CI (px) |
|---|---:|---:|---:|---:|
| Margin vs all matches | 14.002 | [12.628, 15.379] | 3.893 | [2.729, 4.964] |
| Margin vs similarity | 21.981 | [19.790, 24.171] | 4.463 | [2.852, 5.949] |

Margin selection achieved higher frame-level PCK@10 than all matches
on 149 frames, tied on one, and did not win on six. Its mean selected
error was lower on 124 frames.

Against similarity ranking, margin selection achieved higher PCK@10
on 143 frames, tied on six, and did not win on seven. Its mean selected
error was lower on 118 frames.

One-sided paired Wilcoxon signed-rank tests were also performed on
frame-level improvements. Holm correction was applied across the
four comparisons.

| Comparison | Non-zero differences | Raw p-value | Holm-adjusted p-value |
|---|---:|---:|---:|
| PCK@10: Margin vs all | 155 | \(6.59 \times 10^{-27}\) | \(2.64 \times 10^{-26}\) |
| PCK@10: Margin vs similarity | 150 | \(1.19 \times 10^{-25}\) | \(3.56 \times 10^{-25}\) |
| Error: Margin vs all | 156 | \(4.36 \times 10^{-12}\) | \(8.71 \times 10^{-12}\) |
| Error: Margin vs similarity | 156 | \(1.84 \times 10^{-10}\) | \(1.84 \times 10^{-10}\) |

Positive differences were defined as improvements in favour of margin
selection. The tests used a one-sided alternative.

#### Interpretation

Within this sequence, the similarity margin provides a substantially
more effective correspondence-ranking signal than maximum cosine
similarity alone.

The validation-selected top-25% margin rule retained approximately
one quarter of the mutual correspondences while improving held-out
accuracy and reducing mean pixel error. The held-out results and
frame-level analyses support the usefulness of margin-based
confidence selection under the evaluated protocol.

This is a correspondence-selection result, not a change to the DINOv2
feature extractor or the underlying mutual-matching algorithm.
The matching implementation was not modified.

#### Limitations

- The evaluation uses one deformable-object sequence and one common
  source frame; it does not establish generalisation across objects,
  scenes, cameras, or datasets.
- SIFT-derived reference tracks are not independent manual ground truth.
- Adjacent frames may be temporally correlated. Frame-level bootstrap
  intervals and paired tests should therefore be interpreted as
  within-sequence evidence, not independent-object replication.
- The random-selection experiment is a within-frame randomisation
  benchmark, not a substitute for external validation.
- The top-25% retention setting was selected on the validation block.
  Other operating points have not been established as universally
  optimal.
- Accuracy is reported together with retained coverage; the filtered
  result does not imply that rejected correspondences are all incorrect.
- No claim is made that this strategy improves downstream 3D geometric
  verification or robotic navigation. Those effects require separate
  evaluation.

The confidence-margin experiment is retained as a separate research
phase and does not overwrite the historical baseline results.

### 2.4 Confidence-aware selection before 3D geometric verification

#### Research question

Does selecting visual correspondences by descriptor confidence margin
before 3D RANSAC improve the accuracy of geometrically verified
correspondences compared with using all mutual matches or selecting
matches by their maximum cosine similarity?

This experiment evaluates whether the visual confidence signal studied
in Section 2.3 remains useful after geometric verification.

#### Experimental protocol

- Evaluation split: held-out target frames 158–313 (156 frames).
- Reference frame: frame 1.
- Visual correspondences: mutual matches from the existing DINOv2
  matching implementation.
- Strategies:
  1. All mutual correspondences.
  2. Top 25% of mutual correspondences ranked by similarity margin.
  3. Top 25% ranked by maximum cosine similarity.
- The top-25% selection was performed independently per frame.
- Geometry: existing 32×24 centre-sampled XYZ cache.
- Invalid source-target 3D pairs were excluded.
- Geometric verification: 3D RANSAC with threshold 6.0 XYZ coordinate
  units, 2,000 iterations and random seed 42.
- Accuracy: pixel error against the dataset's SIFT-derived reference
  tracks; PCK@10 and PCK@20 use pixel thresholds.
- No matching or geometry source code was changed for this experiment.

The geometry cache is a reconstructed centre-sampled implementation.
It is not established to be byte-for-byte identical to the unavailable
original cache. XYZ coordinate units have not been independently
confirmed; the RANSAC threshold is therefore reported in XYZ coordinate
units, not millimetres.

#### Pooled held-out results

| Metric | All mutual | Top 25% margin | Top 25% similarity |
|---|---:|---:|---:|
| Mutual matches | 11,700 | 11,700 | 11,700 |
| Selected matches | 11,700 | 2,982 | 2,982 |
| Valid 3D pairs | 11,667 | 2,972 | 2,981 |
| RANSAC inliers | 2,564 | 1,140 | 1,053 |
| Selection coverage | 100.00% | 25.49% | 25.49% |
| RANSAC inlier ratio | 21.98% | 38.36% | 35.32% |
| Inlier coverage of all mutual matches | 21.92% | 9.74% | 9.00% |
| Pooled inlier PCK@10 | 74.22% | 81.05% | 62.68% |
| Pooled inlier PCK@20 | 96.14% | 97.28% | 92.69% |
| Pooled inlier mean error | 11.99 px | 9.75 px | 11.17 px |

Pooled PCK values are weighted aggregations of the per-frame percentages
by each frame's RANSAC inlier count. They are approximate to the precision
of the percentages stored in the experiment CSV.

Compared with all mutual matches, margin selection increased pooled
PCK@10 by approximately 6.83 percentage points, increased the RANSAC
inlier ratio by 16.38 percentage points, and reduced pooled mean pixel
error by approximately 2.24 pixels.

At the same selection budget, margin selection produced 1,140 RANSAC
inliers compared with 1,053 for similarity selection. Its pooled PCK@10
was 18.37 percentage points higher than similarity selection.

These accuracy improvements came with reduced correspondence coverage:
margin selection retained 9.74% of all mutual matches as RANSAC inliers,
compared with 21.92% for the all-match strategy. The result is therefore
an accuracy-coverage trade-off, not an improvement in the total number
of available verified correspondences.

#### Frame-level comparisons

Across 156 held-out frames:

- PCK@10: margin versus all — 106 wins, 5 ties, 45 losses.
- PCK@10: margin versus similarity — 116 wins, 12 ties, 28 losses.
- Mean error: margin versus all — lower on 111 frames.
- Mean error: margin versus similarity — lower on 112 frames.

Mean frame-level PCK@10 was 80.16% for margin selection, 72.90% for
all mutual matches and 61.18% for similarity selection.

#### Paired statistical analysis

Paired one-sided Wilcoxon signed-rank tests were performed over the
156 frame-level observations. Holm correction was applied across the
six comparisons.

| Outcome | Comparison | Mean improvement | Holm-adjusted p |
|---|---|---:|---:|
| PCK@10 | Margin vs all | +7.257 pp | 2.821e-7 |
| PCK@10 | Margin vs similarity | +18.982 pp | 1.103e-12 |
| PCK@20 | Margin vs all | +1.370 pp | 0.006789 |
| PCK@20 | Margin vs similarity | +6.329 pp | 1.412e-5 |
| Mean error reduction | Margin vs all | 2.856 px | 2.875e-7 |
| Mean error reduction | Margin vs similarity | 1.916 px | 9.942e-7 |

These are frame-level tests. Their p-values do not account for temporal
dependence between adjacent frames.

#### Temporal block-bootstrap sensitivity analysis

To assess sensitivity to temporal dependence, paired frame-level
improvements were evaluated using a circular moving-block bootstrap
with 10,000 resamples, random seed 2026, and block lengths of 1, 5,
10 and 20 consecutive frames. Positive differences favour margin
selection. The intervals below are 95% percentile bootstrap intervals.

| Outcome and comparison | Block 1 | Block 5 | Block 10 | Block 20 |
|---|---:|---:|---:|---:|
| PCK@10: margin vs all | [4.67, 9.82] | [4.77, 9.86] | [4.78, 9.84] | [4.99, 9.65] |
| PCK@10: margin vs similarity | [14.75, 23.22] | [14.73, 23.21] | [15.37, 22.75] | [15.37, 22.58] |
| PCK@20: margin vs all | [0.11, 2.64] | [-0.02, 2.81] | [-0.20, 3.07] | [-0.26, 3.14] |
| PCK@20: margin vs similarity | [3.76, 9.05] | [3.80, 9.10] | [3.70, 8.93] | [3.89, 8.91] |
| Error reduction: margin vs all (px) | [1.20, 4.67] | [1.23, 4.62] | [1.14, 4.74] | [1.11, 4.81] |
| Error reduction: margin vs similarity (px) | [0.06, 3.67] | [0.25, 3.52] | [0.18, 3.63] | [0.18, 3.71] |

The PCK@10 and mean-error improvements remain positive at all tested
block lengths. PCK@20 improvement over all mutual matches does not:
its interval includes zero for block lengths 5, 10 and 20. PCK@20
improvement over similarity selection remains positive at every tested
block length.

The block bootstrap is a sensitivity analysis, not proof of independence
or generalisation beyond this sequence. Circular blocks also introduce
a wrap-around approximation at the sequence boundary.

#### Interpretation

The results support descriptor confidence margin as a useful ranking
signal for selecting correspondences before 3D geometric verification.
At an equal visual selection budget, margin ranking outperformed
maximum-similarity ranking on the evaluated sequence.

The most robust improvements are in PCK@10 and mean pixel error.
The PCK@20 advantage over all mutual matches is less robust to temporal
block resampling.

Margin filtering substantially reduces the number of retained
correspondences. It should therefore be understood as an accuracy-
coverage trade-off rather than a universally superior replacement for
using all mutual matches.

#### Limitations

- Evaluation uses one deformable-object sequence.
- All target frames share reference frame 1.
- Adjacent frames are temporally related.
- SIFT-derived tracks are reference correspondences, not independent
  manually annotated ground truth.
- The geometry cache is reconstructed and uses a coarse 32×24 grid.
- XYZ coordinate units are not independently verified.
- RANSAC results depend on the stated threshold, iteration budget and
  random seed.
- The experiment does not establish improved downstream tracking,
  reconstruction, manipulation or robotic task performance.
- No independent object, sequence or dataset has yet been evaluated.

The findings are evidence of within-sequence improvement in
confidence-aware 3D correspondence verification, not evidence of
cross-dataset generalisation.

## 3. Geometry-only descriptor experiment

Surface-normal-only matching performed poorly:

| Metric | Recorded result |
|---|---:|
| Coverage | 9.149% |
| Mean error | 188.556 px |
| Mean pair median | 176.366 px |
| PCK@5 | 0.090% |
| PCK@10 | 0.349% |
| PCK@20 | 1.359% |

Normal-only descriptors did not provide reliable standalone
correspondence discrimination in this experiment.

Additional local shape and normal-based reranking investigations
did not demonstrate a consistent improvement over visual matching.

## 4. 3D geometric verification

### 4.1 Historical full-sequence results

The following results were recorded in the earlier research session.
They are retained for historical comparison and are not substituted
for the recovered evaluation results.

| Metric | Visual mutual matches | RANSAC-filtered matches (8 mm exploratory setting) |
|---|---:|---:|
| Coverage (%) | 17.873 | 5.440 |
| Mean error (px) | 17.508 | 11.747 |
| Mean pair median (px) | 9.614 | 7.193 |
| PCK@5 (%) | 20.524 | 28.915 |
| PCK@10 (%) | 53.064 | 74.073 |
| PCK@20 (%) | 80.170 | 96.443 |

The 8 mm result was exploratory and is not the validation-selected
configuration.

### 4.2 Historical RANSAC threshold sensitivity

| Threshold (mm) | Coverage (%) | Inlier ratio (%) | Mean error (px) | Mean pair median (px) | PCK@5 (%) | PCK@10 (%) | PCK@20 (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 3.023 | 16.874 | 10.863 | 7.257 | 29.217 | 74.672 | 96.559 |
| 6 | 4.360 | 24.313 | 11.098 | 7.181 | 29.439 | 75.315 | 96.779 |
| 8 | 5.440 | 30.293 | 11.747 | 7.193 | 28.915 | 74.073 | 96.443 |
| 10 | 6.402 | 35.651 | 11.783 | 7.207 | 28.964 | 73.812 | 96.301 |
| 12 | 7.299 | 40.621 | 11.587 | 7.239 | 29.144 | 73.330 | 96.325 |
| 16 | 8.954 | 49.899 | 12.076 | 7.313 | 28.604 | 72.158 | 95.971 |

In the historical threshold experiment, 6 mm achieved the highest
recorded PCK@10 and PCK@20 among the tested thresholds.

### 4.3 Recovered full-sequence evaluation

The reconstructed pipeline was executed across all 312 source-to-target
pairs. Results were saved incrementally to:

`outputs/recovered_sequence_results.csv`

The regenerated visual matching results reproduce the historical
full-sequence visual metrics to three decimal places.

| Metric | Visual matching | RANSAC-retained correspondences |
|---|---:|---:|
| Coverage (%) | 17.919 | 4.357 |
| Mean error (px) | 17.482 | 11.350 |
| Mean pair median (px) | 9.607 | 7.224 |
| PCK@5 (%) | 20.574 | 29.259 |
| PCK@10 (%) | 53.141 | 74.372 |
| PCK@20 (%) | 80.210 | 96.681 |

Additional recovered evaluation statistics:

- Evaluated pairs: 312/312.
- Mean visual matches per pair: 78.70.
- Mean valid paired 3D correspondences: 78.50.
- Mean RANSAC inliers per pair: 19.43.
- Valid estimated transformations: 312/312.
- Mean per-pair median 3D residual: 3.406 coordinate units.

The regenerated RANSAC results are close to, but not identical to,
the historical results. For example, recovered PCK@10 is 74.372%,
compared with 75.315% in the historical threshold experiment.
The recovered mean error is 11.350 px, compared with 11.098 px.

These differences should remain visible in the report. The recovered
geometry cache was reconstructed using feature-grid centre sampling
of the XYZ maps. It is not established that this reproduces the
original geometry cache or implementation byte-for-byte.

The visual metric agreement does not establish exact equivalence of
the original and reconstructed geometry pipelines.

## 5. Temporal validation and held-out evaluation

The chronological target-frame split is:

- Validation: target frames 2–157 (156 pairs).
- Held-out temporal block: target frames 158–313 (156 pairs).

The 6 mm RANSAC configuration was selected in the historical
validation experiment. The recovered evaluation applies that
configuration to the full sequence and reports the two temporal
blocks separately.

### 5.1 Recovered temporal results

| Metric | Validation | Held-out temporal block |
|---|---:|---:|
| Visual coverage (%) | 17.773 | 18.065 |
| Visual mean error (px) | 17.028 | 17.936 |
| Visual PCK@10 (%) | 53.788 | 52.495 |
| Visual PCK@20 (%) | 80.554 | 79.865 |
| RANSAC coverage (%) | 4.801 | 3.914 |
| RANSAC mean error (px) | 10.157 | 12.543 |
| RANSAC PCK@10 (%) | 75.842 | 72.901 |
| RANSAC PCK@20 (%) | 97.665 | 95.698 |

### 5.2 Pair-level consistency

| Measurement | Validation | Held-out |
|---|---:|---:|
| Pairs with improved PCK@10 | 151/156 | 151/156 |
| Pairs with improved mean error | 142/156 | 129/156 |
| Mean PCK@10 gain (percentage points) | 22.054 | 20.406 |
| Mean error reduction (px) | 6.871 | 5.393 |

PCK@10 improved in 96.79% of pairs in each temporal block.
Mean error decreased in 91.03% of validation pairs and 82.69%
of held-out pairs.

The held-out block shows a modest reduction in performance relative
to validation, while retaining a substantial improvement over
visual-only matching.

This is a temporal holdout within one sequence, not an independent
cross-object or cross-dataset generalisation experiment. All pairs
continue to use frame 1 as their source.

### 5.3 Failure cases

Five pairs in each temporal block did not improve in PCK@10.

Validation failure frames: 116, 17, 77, 90, 43.

Held-out failure frames: 241, 245, 232, 219, 244.

Frame 241 was the largest observed held-out PCK@10 degradation:
visual PCK@10 was 46.48%, compared with 25.00% after RANSAC filtering.
It had 70 valid paired 3D correspondences and 12 retained inliers.

These cases demonstrate that geometric verification does not
improve every pair. A geometrically consistent subset can still
disagree with the 2D reference tracks.

## 6. Diagnostic analysis

The following diagnostics use the recovered per-pair CSV.
They are exploratory associations, not causal findings.

### 6.1 Inlier count

Pearson correlations:

- Inlier count versus PCK@10 gain: -0.201.
- Inlier count versus final RANSAC PCK@10: +0.219.

The 11–15 inlier group had the highest mean PCK@10 gain
(+24.353 percentage points), while the 21+ group had a mean
gain of +18.553 percentage points.

All 91 pairs in the 21+ group improved in PCK@10.
The four pairs in the 0–7 group are too few for a stable
group-level conclusion.

Inlier count alone is not a reliable predictor of the magnitude
of accuracy improvement.

### 6.2 Median 3D residual

Pearson correlations:

- Median 3D residual versus PCK@10 gain: +0.181.
- Median 3D residual versus final RANSAC PCK@10: +0.061.

Across residual quartiles, mean final PCK@10 ranged from
72.613% to 76.230%.

The lowest-residual group had the largest mean inlier count,
but did not achieve the highest final PCK@10. A lower 3D
residual therefore does not necessarily imply better 2D
reference correspondence accuracy.

### 6.3 Retained coverage

Pearson correlations:

- RANSAC coverage versus final PCK@10: +0.216.
- RANSAC coverage versus PCK@10 gain: -0.220.
- RANSAC coverage versus mean error: -0.099.

The highest-coverage quartile had mean coverage of 7.436%
and mean PCK@10 of 77.919%. The lowest-coverage quartile
had mean coverage of 2.380% and mean PCK@10 of 73.511%,
but a larger mean gain over visual matching.

These weak associations illustrate that absolute accuracy,
improvement over baseline, and retained coverage are distinct
measurements. No simple monotonic relationship is established.

## 7. Interpretation

The experiments support the following cautious conclusions:

1. Frozen DINOv2 descriptors provide useful visual correspondence
   signals across deformation states in the evaluated sequence.
2. Symmetric mutual matching and confidence filtering improve
   accuracy among retained correspondences at the cost of coverage.
3. 3D rigid geometric verification substantially improves PCK
   among the retained subset of visual candidates.
4. The PCK@10 improvement is consistent across the two temporal
   blocks, occurring in 151 of 156 pairs in each block.
5. RANSAC has a substantial precision-coverage trade-off:
   recovered full-sequence coverage is approximately 4.36%.
6. Inlier count, median 3D residual, and coverage have only weak
   linear associations with final correspondence accuracy.

The rigid transformation assumption is an approximation for
deformable cloth. RANSAC identifies correspondences compatible
with a single rigid transform; it does not model the complete
non-rigid deformation field.

The reference tracks are SIFT-derived dataset correspondences,
not independent manually annotated ground truth. Results should
therefore be interpreted in the context of this reference signal.

These experiments do not establish general deformable-object
pose estimation, dense non-rigid reconstruction, physical robot
deployment, or robotic manipulation capability.

## 8. Reproducibility and recovery status

The reconstructed source modules, tests, feature cache, geometry
cache, evaluation script, and per-pair results are stored in the
persistent Google Drive project.

Recovered assets and code include:

- `src/deformablefusion/matching.py`
- `src/deformablefusion/geometry.py`
- `tests/`
- `data/EPFL/dinov2_features_32x24/`
- `data/EPFL/geometry_cache_32x24/`
- `scripts/evaluate_sequence.py`
- `outputs/recovered_sequence_results.csv`

The reconstructed unit-test suite passed eight tests.

The full recovered evaluation completed all 312 pairs and saved
the per-pair metrics to the CSV output.

The geometry cache was reconstructed using feature-grid centre
sampling. This recovered implementation is documented as such
and should not be represented as byte-for-byte restoration of
the original temporary runtime.

Historical experiments and recovered experiments are reported
separately wherever their numerical values differ. The recovered
CSV is the primary source for the newly regenerated full-sequence
and temporal-block statistics.


## 7. Local Leave-One-Out Geometric Verification

### 7.1 Motivation

Global RANSAC estimates a single rigid transformation from the available 3D correspondences. This assumption is restrictive for deformable objects because different surface regions may undergo different local motions.

A local leave-one-out verification procedure was investigated as an alternative geometric consistency test. Global RANSAC was retained as the baseline.

### 7.2 Method

For each candidate 3D correspondence, the method:

1. Finds its 16 nearest neighbours in source-frame XYZ space, excluding the candidate itself.
2. Estimates a local rigid transformation from the neighbouring source and target 3D correspondences using the Kabsch algorithm.
3. Applies the estimated transformation to the held-out source point.
4. Computes the Euclidean 3D residual between predicted and observed target points.
5. Accepts the candidate when its residual is below 8 XYZ coordinate units.

The parameters were selected using the validation block and frozen before evaluation on the held-out temporal block.

This method is a local geometric consistency test. It does not assume that the complete deformable object follows a single rigid transformation, but its local rigid-neighbourhood assumption remains an approximation.

### 7.3 Full Held-Out Evaluation

The frozen method was evaluated on all 156 target frames from 158 to 313. Both methods used the same visual correspondences and valid 3D candidate sets.

| Metric | Global RANSAC | Local verification |
|---|---:|---:|
| Evaluated frames | 156 | 156 |
| Reference candidates | 65,463 | 65,463 |
| Retained correspondences | 2,564 | 2,110 |
| Coverage | 3.917% | 3.223% |
| PCK@10 | 74.220% | 75.166% |
| Mean pixel error | 11.991 px | 11.424 px |

Local verification produced a pooled PCK@10 improvement of 0.946 percentage points and reduced mean pixel error by 0.567 pixels. This came at the cost of retaining 454 fewer correspondences.

### 7.4 Per-Frame Analysis

Among 155 frames where both methods retained at least one correspondence:

- Local verification achieved higher PCK@10 on 74 frames.
- Global RANSAC achieved higher PCK@10 on 71 frames.
- Both methods tied on 10 frames.

Mean per-frame PCK@10 was 73.210% for global RANSAC and 74.377% for local verification. Mean per-frame error was 12.541 pixels and 11.855 pixels, respectively.

### 7.5 Statistical Analysis

Paired frame-level differences were evaluated using bootstrap confidence intervals and one-sided Wilcoxon signed-rank tests.

| Measure | Mean paired improvement | 95% bootstrap CI | Wilcoxon p-value |
|---|---:|---:|---:|
| PCK@10 | +1.167 percentage points | [-1.142, 3.528] | 0.348 |
| Mean error reduction | 0.686 px | [-1.324, 2.726] | 0.499 |

Both confidence intervals include zero. Neither statistical test establishes a significant improvement over global RANSAC.

These tests treat frames as paired observations. They do not establish generalisation across independent objects or sequences.

### 7.6 Interpretation and Limitations

Local verification shows a modest aggregate improvement in correspondence accuracy, with reduced retained coverage. However, its per-frame advantage is inconsistent and the paired statistical analysis is inconclusive.

The experiment therefore supports local geometric verification as a promising alternative for further investigation, not as an established replacement for global RANSAC.

Additional limitations include:

- The 3D geometry is sampled on a coarse 32 × 24 feature grid.
- Local neighbourhoods are defined using source-frame geometry.
- Local rigid transformations remain approximations for deformable cloth.
- Evaluation uses SIFT-derived dataset reference tracks rather than independent manual annotations.
- The experiment covers one temporal sequence with frame 1 as the common source.
- The validation-selected parameters have not been independently validated on another sequence.

The local-verifier results should be interpreted as an exploratory ablation. Further evaluation on independent deformable-object sequences is required before making broader claims.

### 7.7 Reproducibility

The full held-out comparison is saved separately at:

`outputs/local_verifier_heldout_156.csv`

The original recovered baseline file remains unchanged:

`outputs/recovered_sequence_results.csv`

The local-verification experiment used frozen parameters of 16 neighbours and an 8-unit XYZ residual threshold.


### 7.8 Local neighbourhood degeneracy audit

The local Kabsch implementation was additionally examined for rank-deficient
neighbourhoods. A synthetic collinear-point test confirmed that the Kabsch
estimator can return a transformation for geometrically underconstrained inputs.

A rank-2 diagnostic was then applied to the local neighbourhoods reconstructed
using the original matching and paired-validity pipeline across all 156 held-out
frames (158–313). Neighbourhoods were assessed independently in source and
target XYZ coordinates using a relative singular-value tolerance of 1e-3.

Results:
- Valid 3D candidate correspondences: 11,667.
- Source neighbourhoods with rank below 2: 0.
- Target neighbourhoods with rank below 2: 0.
- Jointly rank-deficient neighbourhoods: 0.
- Existing local-verification acceptances: 2,110.
- Acceptances that the proposed rank-2 safeguard would reject: 0.

Thus, the identified synthetic degeneracy did not occur in the audited held-out
neighbourhoods. The diagnostic safeguard would not change the reported held-out
results. The Kabsch implementation was therefore left unchanged.

This audit addresses rank deficiency only; it does not establish robustness to
all forms of poor conditioning or geometric ambiguity.
