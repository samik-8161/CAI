"""
Head Proxy Baseline for Gaze Forecasting on D-SAV360 dataset.

Handles 85 CSV files each for gaze and head data.

Usage:
    python head_proxy_baseline.py \
        --gaze_dir /path/to/gaze_csvs/ \
        --head_dir /path/to/head_csvs/ \
        --kfold_dir /path/to/AViSal360/kfolds \
        --fold 0 \
        --target_hz 30
"""

import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path


# ─────────────────────────────────────────────
# 1. UV → 3D unit vector
# ─────────────────────────────────────────────

def uv_to_xyz(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    phi   = (u - 0.5) * 2.0 * np.pi   # azimuth
    theta = (0.5 - v) * np.pi          # elevation
    x = np.cos(theta) * np.cos(phi)
    y = np.cos(theta) * np.sin(phi)
    z = np.sin(theta)
    return np.stack([x, y, z], axis=-1)


# ─────────────────────────────────────────────
# 2. Angular error
# ─────────────────────────────────────────────

def angular_error_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    v1 = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-8)
    v2 = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
    dot = np.clip((v1 * v2).sum(axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


# ─────────────────────────────────────────────
# 3. Detect sampling rate from a sorted timestamp array
# ─────────────────────────────────────────────

def detect_hz(t_array: np.ndarray, unit: str = 'ms') -> float:
    """Estimate Hz from median gap between consecutive timestamps."""
    diffs = np.diff(t_array)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 0.0
    median_gap = np.median(diffs)
    if unit == 'ms':
        return 1000.0 / median_gap
    else:  # seconds
        return 1.0 / median_gap


# ─────────────────────────────────────────────
# 4. Downsample a group to target_hz
#    Works by picking samples closest to ideal regular grid
# ─────────────────────────────────────────────

def downsample_group(df: pd.DataFrame, t_col: str,
                     orig_hz: float, target_hz: int) -> pd.DataFrame:
    """
    Downsample by keeping every k-th sample where k = round(orig_hz / target_hz).
    Falls back to k=1 if orig_hz <= target_hz.
    """
    k = max(1, round(orig_hz / target_hz))
    return df.iloc[::k].reset_index(drop=True)


# ─────────────────────────────────────────────
# 5. Load all CSVs from a directory
# ─────────────────────────────────────────────

def load_all_csvs(directory: str, t_unit: str, target_hz: int) -> pd.DataFrame:
    """
    Load all CSV files from a directory, convert timestamps to ms,
    detect Hz per (video, id) group, and downsample.

    t_unit: 'ms' for gaze, 's' for head
    """
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {directory}")

    print(f"  Found {len(files)} CSV files in {directory}")

    all_groups = []
    for fpath in files:
        df = pd.read_csv(fpath)

        # Unify timestamp to milliseconds
        if t_unit == 's':
            df['t'] = df['t'] * 1000.0

        df = df.sort_values(['video', 'id', 't']).reset_index(drop=True)

        for (video, pid), grp in df.groupby(['video', 'id'], sort=False):
            grp = grp.reset_index(drop=True)
            orig_hz = detect_hz(grp['t'].values, unit='ms')
            if orig_hz < 1:
                continue
            downsampled = downsample_group(grp, 't', orig_hz, target_hz)
            all_groups.append(downsampled)

    return pd.concat(all_groups, ignore_index=True)


# ─────────────────────────────────────────────
# 6. Align head and gaze by nearest timestamp
# ─────────────────────────────────────────────

def align_head_gaze(gaze_df: pd.DataFrame, head_df: pd.DataFrame,
                    target_hz: int) -> pd.DataFrame:
    max_gap_ms = 1000.0 / target_hz  # max allowed temporal gap = 1 frame

    aligned_rows = []
    skipped = 0

    for (video, pid), g_grp in gaze_df.groupby(['video', 'id']):
        h_grp = head_df[(head_df['video'] == video) & (head_df['id'] == pid)]
        if h_grp.empty:
            skipped += 1
            continue

        g_t = g_grp['t'].values
        h_t = h_grp['t'].values

        # Nearest-neighbour match
        idx = np.searchsorted(h_t, g_t, side='left')
        idx = np.clip(idx, 0, len(h_t) - 1)
        idx_left = np.clip(idx - 1, 0, len(h_t) - 1)
        closer_left = np.abs(h_t[idx_left] - g_t) < np.abs(h_t[idx] - g_t)
        idx = np.where(closer_left, idx_left, idx)

        h_matched = h_grp.iloc[idx].reset_index(drop=True)
        g_reset   = g_grp.reset_index(drop=True)
        dt        = np.abs(g_t - h_t[idx])

        merged = pd.DataFrame({
            'video':  video,
            'id':     pid,
            't_gaze': g_reset['t'].values,
            'u_gaze': g_reset['u'].values,
            'v_gaze': g_reset['v'].values,
            't_head': h_matched['t'].values,
            'u_head': h_matched['u'].values,
            'v_head': h_matched['v'].values,
            'dt_ms':  dt,
        })

        # Optionally filter out poorly aligned pairs
        # merged = merged[merged['dt_ms'] <= max_gap_ms]
        aligned_rows.append(merged)

    if skipped:
        print(f"  WARNING: {skipped} (video, id) groups had no matching head data")

    return pd.concat(aligned_rows, ignore_index=True)


# ─────────────────────────────────────────────
# 7. Load AViSal360 k-fold test split
# ─────────────────────────────────────────────

def load_test_videos(kfold_dir: str, fold: int) -> list:
    """
    Try common naming patterns used in the AViSal360 repo.
    Adjust if needed based on actual file structure.
    """
    candidates = [
        Path(kfold_dir) / f"fold_{fold}" / "test.txt",
        Path(kfold_dir) / f"fold{fold}" / "test.txt",
        Path(kfold_dir) / f"fold_{fold}_test.txt",
        Path(kfold_dir) / f"test_fold{fold}.txt",
    ]
    for p in candidates:
        if p.exists():
            with open(p) as f:
                return [line.strip() for line in f if line.strip()]

    # List what's actually in the kfold dir to help debug
    print(f"  Could not find test split. Contents of {kfold_dir}:")
    for item in sorted(Path(kfold_dir).rglob("*")):
        print(f"    {item}")
    raise FileNotFoundError(f"No test split file found for fold {fold} in {kfold_dir}")


# ─────────────────────────────────────────────
# 8. Main evaluation
# ─────────────────────────────────────────────

def evaluate(args):
    print(f"\n[1] Loading gaze data (t in ms)...")
    gaze_df = load_all_csvs(args.gaze_dir, t_unit='ms', target_hz=args.target_hz)
    print(f"    Total gaze samples after downsampling: {len(gaze_df)}")
    print(f"    Videos: {sorted(gaze_df['video'].unique())}")

    print(f"\n[2] Loading head data (t in seconds → converted to ms)...")
    head_df = load_all_csvs(args.head_dir, t_unit='s', target_hz=args.target_hz)
    print(f"    Total head samples after downsampling: {len(head_df)}")

    print(f"\n[3] Aligning head and gaze by nearest timestamp...")
    aligned = align_head_gaze(gaze_df, head_df, args.target_hz)
    print(f"    Aligned pairs total: {len(aligned)}")
    print(f"    Mean head-gaze time gap: {aligned['dt_ms'].mean():.2f} ms")
    large_gap = (aligned['dt_ms'] > 1000.0 / args.target_hz).sum()
    if large_gap:
        print(f"    WARNING: {large_gap} pairs exceed 1-frame temporal gap")

    # Filter to test set
    if args.kfold_dir:
        print(f"\n[4] Loading test split (fold {args.fold})...")
        test_videos = load_test_videos(args.kfold_dir, args.fold)
        # video column may be int or str — try both
        test_videos_str = [str(v) for v in test_videos]
        aligned['video_str'] = aligned['video'].astype(str)
        aligned = aligned[aligned['video_str'].isin(test_videos_str)].reset_index(drop=True)
        print(f"    Test videos: {test_videos}")
        print(f"    Test set samples: {len(aligned)}")
    else:
        print("\n[4] No kfold_dir provided — evaluating on full dataset.")

    if aligned.empty:
        print("ERROR: No samples in test set. Check video names match kfold split.")
        return

    # Compute angular errors
    print(f"\n[5] Computing angular errors...")
    gaze_xyz = uv_to_xyz(aligned['u_gaze'].values, aligned['v_gaze'].values)
    head_xyz = uv_to_xyz(aligned['u_head'].values, aligned['v_head'].values)
    errors   = angular_error_deg(head_xyz, gaze_xyz)
    aligned['angular_error'] = errors

    print("\n" + "="*45)
    print("  Head Proxy Baseline — Results")
    print("="*45)
    print(f"  Mean Angular Error : {errors.mean():.4f}°")
    print(f"  Median             : {np.median(errors):.4f}°")
    print(f"  Std                : {errors.std():.4f}°")
    print(f"  Min / Max          : {errors.min():.4f}° / {errors.max():.4f}°")
    print(f"  Samples evaluated  : {len(errors)}")

    print("\n  Per-video mean angular error:")
    per_video = aligned.groupby('video')['angular_error'].mean().sort_values()
    for vid, err in per_video.items():
        print(f"    Video {vid}: {err:.4f}°")

    # Save results
    out_path = Path(args.out_dir) / f"head_proxy_fold{args.fold}_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(out_path, index=False)
    print(f"\n  Full results saved to: {out_path}")

    return errors


# ─────────────────────────────────────────────
# 9. CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Head Proxy Baseline — D-SAV360")
    parser.add_argument("--gaze_dir", required=True,
                        help="Directory containing gaze CSV files")
    parser.add_argument("--head_dir", required=True,
                        help="Directory containing head CSV files")
    parser.add_argument("--kfold_dir", default=None,
                        help="Path to AViSal360 kfolds directory (optional)")
    parser.add_argument("--fold", type=int, default=0,
                        help="Which fold to use as test set (default: 0)")
    parser.add_argument("--target_hz", type=int, default=30,
                        help="Target sampling rate after downsampling (default: 30)")
    parser.add_argument("--out_dir", default="results",
                        help="Directory to save output CSV (default: results/)")
    args = parser.parse_args()
    evaluate(args)
