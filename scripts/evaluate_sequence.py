
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from deformablefusion.matching import match_reference_points
from deformablefusion.geometry import get_nearest_xyz, run_ransac_3d

DATASET = PROJECT / "data/EPFL/kinect_tshirt"
FEATURES = PROJECT / "data/EPFL/dinov2_features_32x24"
GEOMETRY = PROJECT / "data/EPFL/geometry_cache_32x24"
OUTPUT = PROJECT / "outputs"

def metrics(errors):
    if len(errors) == 0:
        return {
            "mean_error_px": np.nan,
            "median_error_px": np.nan,
            "pck5_pct": np.nan,
            "pck10_pct": np.nan,
            "pck20_pct": np.nan,
        }

    return {
        "mean_error_px": float(np.mean(errors)),
        "median_error_px": float(np.median(errors)),
        "pck5_pct": float(np.mean(errors < 5) * 100),
        "pck10_pct": float(np.mean(errors < 10) * 100),
        "pck20_pct": float(np.mean(errors < 20) * 100),
    }

def evaluate_pair(target_frame, threshold=6.0, iterations=2000):
    tracks_path = (
        DATASET / "matches_9x9"
        / f"sift_matches_2d_1_{target_frame}.txt"
    )

    tracks = np.loadtxt(tracks_path)
    source_points = tracks[:, :2]
    target_gt = tracks[:, 2:4]

    source_features = np.load(FEATURES / "frame_001.npy")
    target_features = np.load(FEATURES / f"frame_{target_frame:03d}.npy")

    result = match_reference_points(
        source_features,
        target_features,
        source_points,
    )

    query_ids = result["query_indices"]
    visual_errors = np.linalg.norm(
        result["target_points"] - target_gt[query_ids], axis=1
    )

    row = {
        "target_frame": target_frame,
        "reference_tracks": len(tracks),
        "visual_matches": len(query_ids),
        "visual_coverage_pct": len(query_ids) / len(tracks) * 100,
        **{f"visual_{k}": v for k, v in metrics(visual_errors).items()},
    }

    source_cache = np.load(GEOMETRY / "frame_001.npz")
    target_cache = np.load(GEOMETRY / f"frame_{target_frame:03d}.npz")

    source_xyz, source_valid = get_nearest_xyz(
        result["source_points"],
        source_cache["geometry_xyz"],
        source_cache["geometry_valid"],
    )
    target_xyz, target_valid = get_nearest_xyz(
        result["target_points"],
        target_cache["geometry_xyz"],
        target_cache["geometry_valid"],
    )

    valid = source_valid & target_valid
    valid_ids = np.flatnonzero(valid)

    A = source_xyz[valid]
    B = target_xyz[valid]

    if len(A) >= 3:
        inliers, R, t = run_ransac_3d(
            A, B,
            threshold=threshold,
            iterations=iterations,
            seed=42,
        )
    else:
        inliers = np.zeros(len(A), dtype=bool)
        R, t = None, None

    inlier_query_ids = query_ids[valid_ids[inliers]]
    ransac_errors = np.linalg.norm(
        result["target_points"][valid_ids[inliers]]
        - target_gt[inlier_query_ids],
        axis=1,
    )

    row.update({
        "valid_3d_pairs": len(A),
        "ransac_inliers": int(inliers.sum()),
        "ransac_inlier_ratio_pct": (
            float(inliers.mean() * 100) if len(inliers) else 0.0
        ),
        "ransac_coverage_pct": (
            float(inliers.sum() / len(tracks) * 100)
        ),
        "ransac_transform_valid": R is not None,
        **{f"ransac_{k}": v for k, v in metrics(ransac_errors).items()},
    })

    if R is not None:
        residuals = np.linalg.norm((R @ A.T).T + t - B, axis=1)
        row["median_3d_residual"] = float(np.median(residuals[inliers]))
    else:
        row["median_3d_residual"] = np.nan

    return row

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=6.0)
    parser.add_argument("--iterations", type=int, default=2000)
    args = parser.parse_args()

    OUTPUT.mkdir(exist_ok=True)
    output_file = OUTPUT / "recovered_sequence_results.csv"

    files = list((DATASET / "matches_9x9").glob(
        "sift_matches_2d_1_*.txt"
    ))

    pairs = []
    for path in files:
        match = re.fullmatch(r"sift_matches_2d_1_(\d+)\.txt", path.name)
        if match:
            pairs.append(int(match.group(1)))

    pairs = sorted(pairs)
    if args.limit:
        pairs = pairs[:args.limit]

    existing = {}
    if output_file.exists():
        with output_file.open(newline="") as f:
            for row in csv.DictReader(f):
                existing[int(row["target_frame"])] = row

    fieldnames = None
    for frame in pairs:
        if frame in existing:
            print(f"Skipping frame {frame}: already evaluated")
            continue

        row = evaluate_pair(
            frame,
            threshold=args.threshold,
            iterations=args.iterations,
        )

        if fieldnames is None:
            fieldnames = list(row.keys())

        existing[frame] = row

        with output_file.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for key in sorted(existing):
                writer.writerow(existing[key])

        print(
            f"Frame {frame}: "
            f"visual={row['visual_matches']}/{row['reference_tracks']}, "
            f"3D={row['valid_3d_pairs']}, "
            f"RANSAC={row['ransac_inliers']}"
        )

    print("\nEvaluation checkpoint:", output_file)
    print("Saved pairs:", len(existing))

if __name__ == "__main__":
    main()
