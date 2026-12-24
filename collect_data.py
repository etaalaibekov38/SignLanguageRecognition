from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from gesture_utils import (
    ALPHABET,
    ASL_HINTS,
    DATASET_DIR,
    MOTION_FEATURE_COUNT,
    MOTION_LETTERS,
    STATIC_FEATURE_COUNT,
    STATIC_LETTERS,
    HandTracker,
    compute_palm_size,
    draw_motion_trail,
    extract_motion_features,
    extract_static_features,
    mirror_landmarks_x,
)

# ---------------------------------------------------------------------------
# CSV Storage Helpers
# ---------------------------------------------------------------------------
def get_letter_csv_path(letter: str, dataset_dir: str = DATASET_DIR) -> str:
    """Return the CSV file path for a given alphabet letter."""
    return os.path.join(dataset_dir, f"{letter.upper()}.csv")


def get_feature_headers(letter: str) -> List[str]:
    """Return CSV column names for either a static or motion letter."""
    count = MOTION_FEATURE_COUNT if letter.upper() in MOTION_LETTERS else STATIC_FEATURE_COUNT
    return ["label"] + [f"f{i}" for i in range(count)]


def count_existing_samples(letter: str, dataset_dir: str = DATASET_DIR) -> int:
    """Count how many training rows already exist in dataset/<LETTER>.csv."""
    path = get_letter_csv_path(letter, dataset_dir)
    if not os.path.isfile(path):
        return 0
    with open(path, "r", encoding="utf-8", newline="") as file_obj:
        reader = csv.reader(file_obj)
        rows = list(reader)
    return max(0, len(rows) - 1)


def append_sample(
    letter: str,
    features: np.ndarray,
    dataset_dir: str = DATASET_DIR,
) -> int:
    """Append one feature vector to dataset/<LETTER>.csv and return new total."""
    os.makedirs(dataset_dir, exist_ok=True)
    letter = letter.upper()
    path = get_letter_csv_path(letter, dataset_dir)
    write_header = not os.path.isfile(path) or os.path.getsize(path) == 0

    with open(path, "a", encoding="utf-8", newline="") as file_obj:
        writer = csv.writer(file_obj)
        if write_header:
            writer.writerow(get_feature_headers(letter))
        writer.writerow([letter] + [f"{float(val):.6f}" for val in features])

    return count_existing_samples(letter, dataset_dir)


def write_letter_samples(
    letter: str,
    feature_rows: List[np.ndarray],
    dataset_dir: str = DATASET_DIR,
) -> None:
    """Overwrite dataset/<LETTER>.csv with a full list of feature vectors."""
    os.makedirs(dataset_dir, exist_ok=True)
    letter = letter.upper()
    path = get_letter_csv_path(letter, dataset_dir)
    with open(path, "w", encoding="utf-8", newline="") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(get_feature_headers(letter))
        for feat in feature_rows:
            writer.writerow([letter] + [f"{float(val):.6f}" for val in feat])


def clear_letter_samples(letter: str, dataset_dir: str = DATASET_DIR) -> None:
    """Delete dataset/<LETTER>.csv so the user can record fresh personal data."""
    path = get_letter_csv_path(letter, dataset_dir)
    if os.path.isfile(path):
        os.remove(path)


def print_dataset_summary(dataset_dir: str = DATASET_DIR) -> None:
    """Print a beginner-friendly table of sample counts for all 26 letters."""
    print("\n=== ASL Dataset Summary ===")
    print(f"Folder: {dataset_dir}\n")
    total = 0
    for idx, letter in enumerate(ALPHABET):
        count = count_existing_samples(letter, dataset_dir)
        total += count
        kind = "MOTION" if letter in MOTION_LETTERS else "STATIC"
        print(f"  {letter} ({kind}): {count:4d}", end="\n" if (idx + 1) % 4 == 0 else "  |")
    print(f"\n\nTotal samples across A-Z: {total}\n")


# ---------------------------------------------------------------------------
# 3D Anatomical Starter Dataset Generator (for immediate out-of-the-box setup)
# ---------------------------------------------------------------------------
def _rotate_3d(points: np.ndarray, rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Rotate 3D points by pitch (X), yaw (Y), and roll (Z) angles in degrees."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return points @ (rot_z @ rot_y @ rot_x).T


def _build_finger_chain(
    mcp: np.ndarray,
    lengths: Tuple[float, float, float],
    splay_deg: float,
    curl_mcp: float,
    curl_pip: float,
    curl_dip: float,
    z_shift: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build PIP, DIP, and TIP 3D coordinates from a finger's MCP joint using
    simple anatomical flexion angles (0 deg = straight up, 90 deg = toward camera,
    180 deg = curled downward into the palm).
    """
    splay = math.radians(splay_deg)
    lateral_x = math.sin(splay)
    up_scale = math.cos(splay)

    def segment_vec(length: float, cumulative_curl_deg: float) -> np.ndarray:
        rad = math.radians(cumulative_curl_deg)
        # Forward curl moves from -y (up) -> -z (towards camera) -> +y (down)
        dy = -math.cos(rad) * up_scale
        dz = -math.sin(rad)
        dx = lateral_x * max(0.25, abs(math.cos(rad)))
        vec = np.array([dx, dy, dz], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / max(norm, 1e-6)) * length

    c1 = curl_mcp
    c2 = curl_mcp + curl_pip
    c3 = curl_mcp + curl_pip + curl_dip

    pip = mcp + segment_vec(lengths[0], c1)
    dip = pip + segment_vec(lengths[1], c2)
    tip = dip + segment_vec(lengths[2], c3)

    if z_shift != 0.0:
        pip = pip + np.array([0.0, 0.0, z_shift], dtype=np.float32)
        dip = dip + np.array([0.0, 0.0, z_shift], dtype=np.float32)
        tip = tip + np.array([0.0, 0.0, z_shift], dtype=np.float32)
    return pip, dip, tip


def _build_static_asl_pose(letter: str, rng: np.random.Generator) -> np.ndarray:
    """
    Generate one anatomically modeled 21-landmark 3D hand pose for an ASL static
    letter with realistic variation in finger angles, hand rotation, and scale.
    Coordinate convention matches MediaPipe on a mirrored webcam frame:
      x: left (-) to right (+), y: top (-) to bottom (+), z: closer (-) to far (+).
    """
    lm = np.zeros((21, 3), dtype=np.float32)

    # Palm anchor joints in local palm-normalized coordinates.
    lm[0] = [0.00, 0.00, 0.00]    # Wrist
    lm[1] = [-0.30, -0.24, -0.05]  # Thumb CMC
    lm[5] = [-0.34, -0.96, -0.02]  # Index MCP
    lm[9] = [-0.08, -1.04, 0.00]   # Middle MCP
    lm[13] = [0.18, -0.98, 0.02]   # Ring MCP
    lm[17] = [0.40, -0.86, 0.05]   # Pinky MCP

    # Slight individual hand proportion variation.
    bone_scale = rng.uniform(0.92, 1.08)
    finger_lengths = {
        "index": (0.43 * bone_scale, 0.28 * bone_scale, 0.22 * bone_scale),
        "middle": (0.47 * bone_scale, 0.31 * bone_scale, 0.24 * bone_scale),
        "ring": (0.43 * bone_scale, 0.29 * bone_scale, 0.22 * bone_scale),
        "pinky": (0.35 * bone_scale, 0.22 * bone_scale, 0.18 * bone_scale),
    }

    # Default pose: curled fist.
    # Each tuple: (splay_deg, curl_mcp, curl_pip, curl_dip)
    fingers: Dict[str, Tuple[float, float, float, float]] = {
        "index": (-4.0, 88.0, 82.0, 35.0),
        "middle": (0.0, 92.0, 85.0, 35.0),
        "ring": (4.0, 94.0, 85.0, 35.0),
        "pinky": (8.0, 95.0, 84.0, 35.0),
    }
    # Thumb joints (MCP=2, IP=3, TIP=4) relative to wrist.
    thumb_pts = np.array(
        [[-0.50, -0.58, -0.10], [-0.56, -0.88, -0.14], [-0.54, -1.16, -0.14]],
        dtype=np.float32,
    )
    hand_rot = (0.0, 0.0, 0.0)  # (pitch_x, yaw_y, roll_z)
    custom_z_shifts = {"index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}

    if letter == "A":
        # Fist with thumb straight up resting beside the index finger.
        thumb_pts = np.array(
            [[-0.52, -0.56, -0.06], [-0.62, -0.88, -0.08], [-0.58, -1.20, -0.08]],
            dtype=np.float32,
        )
    elif letter == "B":
        # All four fingers straight up together; thumb folded across palm.
        fingers["index"] = (-2.0, 4.0, 4.0, 3.0)
        fingers["middle"] = (0.0, 3.0, 4.0, 3.0)
        fingers["ring"] = (2.0, 4.0, 5.0, 3.0)
        fingers["pinky"] = (4.0, 6.0, 6.0, 4.0)
        thumb_pts = np.array(
            [[-0.36, -0.54, -0.14], [-0.14, -0.66, -0.22], [0.10, -0.68, -0.24]],
            dtype=np.float32,
        )
    elif letter == "C":
        # Curved open C shape seen at a slight side angle.
        fingers["index"] = (-6.0, 36.0, 44.0, 36.0)
        fingers["middle"] = (-2.0, 38.0, 45.0, 36.0)
        fingers["ring"] = (2.0, 40.0, 46.0, 36.0)
        fingers["pinky"] = (6.0, 42.0, 46.0, 36.0)
        thumb_pts = np.array(
            [[-0.46, -0.44, -0.24], [-0.52, -0.56, -0.54], [-0.46, -0.68, -0.82]],
            dtype=np.float32,
        )
        hand_rot = (0.0, 52.0, -8.0)
    elif letter == "D":
        # Index straight up; thumb touches middle/ring/pinky fingertips in a circle.
        fingers["index"] = (-3.0, 4.0, 4.0, 2.0)
        fingers["middle"] = (-2.0, 55.0, 62.0, 42.0)
        fingers["ring"] = (2.0, 62.0, 65.0, 42.0)
        fingers["pinky"] = (6.0, 68.0, 65.0, 42.0)
        thumb_pts = np.array(
            [[-0.42, -0.56, -0.18], [-0.28, -0.78, -0.44], [-0.08, -0.94, -0.54]],
            dtype=np.float32,
        )
    elif letter == "E":
        # Four fingers curled tightly downward above a tucked horizontal thumb.
        fingers["index"] = (-3.0, 62.0, 95.0, 55.0)
        fingers["middle"] = (0.0, 64.0, 96.0, 55.0)
        fingers["ring"] = (3.0, 66.0, 96.0, 55.0)
        fingers["pinky"] = (6.0, 68.0, 94.0, 52.0)
        thumb_pts = np.array(
            [[-0.38, -0.48, -0.16], [-0.14, -0.54, -0.28], [0.16, -0.58, -0.30]],
            dtype=np.float32,
        )
    elif letter == "F":
        # Index tip pinches thumb tip; middle, ring, pinky straight up and slightly spread.
        fingers["index"] = (-6.0, 58.0, 68.0, 44.0)
        fingers["middle"] = (-4.0, 6.0, 5.0, 4.0)
        fingers["ring"] = (6.0, 6.0, 5.0, 4.0)
        fingers["pinky"] = (16.0, 8.0, 6.0, 4.0)
        thumb_pts = np.array(
            [[-0.48, -0.54, -0.18], [-0.46, -0.78, -0.38], [-0.36, -0.96, -0.44]],
            dtype=np.float32,
        )
    elif letter == "G":
        # Index pointing horizontally sideways with thumb parallel below.
        fingers["index"] = (-4.0, 6.0, 6.0, 4.0)
        fingers["middle"] = (0.0, 96.0, 86.0, 35.0)
        fingers["ring"] = (4.0, 98.0, 86.0, 35.0)
        fingers["pinky"] = (8.0, 98.0, 86.0, 35.0)
        thumb_pts = np.array(
            [[-0.48, -0.60, -0.14], [-0.56, -0.96, -0.18], [-0.54, -1.32, -0.18]],
            dtype=np.float32,
        )
        hand_rot = (0.0, 15.0, -86.0)
    elif letter == "H":
        # Index and middle fingers extended together pointing horizontally sideways.
        fingers["index"] = (-2.0, 6.0, 5.0, 4.0)
        fingers["middle"] = (1.0, 6.0, 5.0, 4.0)
        fingers["ring"] = (4.0, 96.0, 86.0, 35.0)
        fingers["pinky"] = (8.0, 98.0, 86.0, 35.0)
        thumb_pts = np.array(
            [[-0.36, -0.52, -0.16], [-0.14, -0.64, -0.26], [0.10, -0.66, -0.28]],
            dtype=np.float32,
        )
        hand_rot = (0.0, 12.0, -86.0)
    elif letter == "I":
        # Pinky straight up; other fingers curled; thumb folded over front.
        fingers["pinky"] = (8.0, 5.0, 5.0, 3.0)
        thumb_pts = np.array(
            [[-0.44, -0.56, -0.16], [-0.24, -0.76, -0.34], [-0.02, -0.82, -0.38]],
            dtype=np.float32,
        )
    elif letter == "K":
        # Index straight up, middle angled forward-out, thumb pressed up between them.
        fingers["index"] = (-12.0, 6.0, 5.0, 4.0)
        fingers["middle"] = (14.0, 34.0, 8.0, 5.0)
        fingers["ring"] = (6.0, 95.0, 85.0, 35.0)
        fingers["pinky"] = (10.0, 95.0, 85.0, 35.0)
        thumb_pts = np.array(
            [[-0.44, -0.60, -0.14], [-0.34, -0.92, -0.26], [-0.18, -1.24, -0.30]],
            dtype=np.float32,
        )
    elif letter == "L":
        # Index straight up and thumb straight out horizontally forming an L.
        fingers["index"] = (-2.0, 4.0, 4.0, 2.0)
        thumb_pts = np.array(
            [[-0.64, -0.40, -0.04], [-0.96, -0.46, -0.04], [-1.26, -0.50, -0.04]],
            dtype=np.float32,
        )
    elif letter == "M":
        # Index, middle, ring draped down over tucked thumb (thumb peeks near ring/pinky).
        fingers["index"] = (-2.0, 112.0, 62.0, 28.0)
        fingers["middle"] = (0.0, 114.0, 64.0, 28.0)
        fingers["ring"] = (2.0, 116.0, 64.0, 28.0)
        fingers["pinky"] = (8.0, 108.0, 80.0, 32.0)
        thumb_pts = np.array(
            [[-0.30, -0.46, -0.14], [0.00, -0.62, -0.22], [0.28, -0.74, -0.26]],
            dtype=np.float32,
        )
        hand_rot = (18.0, 0.0, 0.0)
    elif letter == "N":
        # Index and middle draped down over tucked thumb (thumb peeks between middle & ring).
        fingers["index"] = (-2.0, 112.0, 62.0, 28.0)
        fingers["middle"] = (0.0, 114.0, 64.0, 28.0)
        fingers["ring"] = (6.0, 102.0, 86.0, 36.0)
        fingers["pinky"] = (10.0, 104.0, 86.0, 36.0)
        thumb_pts = np.array(
            [[-0.34, -0.48, -0.14], [-0.10, -0.66, -0.22], [0.08, -0.82, -0.28]],
            dtype=np.float32,
        )
        hand_rot = (18.0, 0.0, 0.0)
    elif letter == "O":
        # All fingertips curved forward to touch the thumb tip forming a closed O.
        fingers["index"] = (-4.0, 52.0, 62.0, 48.0)
        fingers["middle"] = (-1.0, 54.0, 64.0, 48.0)
        fingers["ring"] = (2.0, 56.0, 64.0, 48.0)
        fingers["pinky"] = (5.0, 58.0, 62.0, 46.0)
        thumb_pts = np.array(
            [[-0.44, -0.48, -0.26], [-0.42, -0.72, -0.56], [-0.28, -0.96, -0.68]],
            dtype=np.float32,
        )
        hand_rot = (0.0, 44.0, -6.0)
    elif letter == "P":
        # Like K tilted sharply downward.
        fingers["index"] = (-10.0, 12.0, 6.0, 4.0)
        fingers["middle"] = (12.0, 42.0, 10.0, 6.0)
        fingers["ring"] = (6.0, 95.0, 85.0, 35.0)
        fingers["pinky"] = (10.0, 95.0, 85.0, 35.0)
        thumb_pts = np.array(
            [[-0.44, -0.60, -0.14], [-0.34, -0.92, -0.26], [-0.18, -1.24, -0.30]],
            dtype=np.float32,
        )
        hand_rot = (22.0, 12.0, -148.0)
    elif letter == "Q":
        # Like G pointing straight downward.
        fingers["index"] = (-4.0, 8.0, 6.0, 4.0)
        fingers["middle"] = (0.0, 96.0, 86.0, 35.0)
        fingers["ring"] = (4.0, 98.0, 86.0, 35.0)
        fingers["pinky"] = (8.0, 98.0, 86.0, 35.0)
        thumb_pts = np.array(
            [[-0.48, -0.60, -0.14], [-0.56, -0.96, -0.18], [-0.54, -1.32, -0.18]],
            dtype=np.float32,
        )
        hand_rot = (18.0, 10.0, -168.0)
    elif letter == "R":
        # Index and middle straight up and crossed over each other.
        fingers["index"] = (11.0, 5.0, 5.0, 4.0)
        fingers["middle"] = (-13.0, 8.0, 6.0, 4.0)
        custom_z_shifts["index"] = -0.06
        custom_z_shifts["middle"] = 0.06
        thumb_pts = np.array(
            [[-0.42, -0.54, -0.16], [-0.20, -0.72, -0.32], [0.06, -0.78, -0.36]],
            dtype=np.float32,
        )
    elif letter == "S":
        # Tight fist with thumb wrapped horizontally across front of curled fingers.
        fingers["index"] = (-2.0, 94.0, 86.0, 38.0)
        fingers["middle"] = (0.0, 96.0, 86.0, 38.0)
        fingers["ring"] = (2.0, 96.0, 86.0, 38.0)
        fingers["pinky"] = (6.0, 96.0, 86.0, 38.0)
        thumb_pts = np.array(
            [[-0.44, -0.58, -0.22], [-0.18, -0.82, -0.44], [0.14, -0.86, -0.48]],
            dtype=np.float32,
        )
    elif letter == "T":
        # Fist with thumb tucked snugly between index and middle fingers.
        fingers["index"] = (-4.0, 106.0, 74.0, 36.0)
        fingers["middle"] = (2.0, 96.0, 86.0, 36.0)
        fingers["ring"] = (5.0, 96.0, 86.0, 36.0)
        fingers["pinky"] = (8.0, 96.0, 86.0, 36.0)
        thumb_pts = np.array(
            [[-0.42, -0.58, -0.16], [-0.30, -0.84, -0.32], [-0.22, -1.04, -0.44]],
            dtype=np.float32,
        )
    elif letter == "U":
        # Index and middle straight up pressed tightly together.
        fingers["index"] = (4.0, 4.0, 4.0, 3.0)
        fingers["middle"] = (-3.0, 4.0, 4.0, 3.0)
        thumb_pts = np.array(
            [[-0.40, -0.54, -0.16], [-0.16, -0.70, -0.32], [0.12, -0.76, -0.36]],
            dtype=np.float32,
        )
    elif letter == "V":
        # Index and middle straight up spread apart in a V.
        fingers["index"] = (-16.0, 4.0, 4.0, 3.0)
        fingers["middle"] = (15.0, 4.0, 4.0, 3.0)
        thumb_pts = np.array(
            [[-0.40, -0.54, -0.16], [-0.16, -0.70, -0.32], [0.12, -0.76, -0.36]],
            dtype=np.float32,
        )
    elif letter == "W":
        # Index, middle, and ring straight up and spread apart in a W.
        fingers["index"] = (-16.0, 4.0, 4.0, 3.0)
        fingers["middle"] = (0.0, 4.0, 4.0, 3.0)
        fingers["ring"] = (16.0, 5.0, 5.0, 3.0)
        fingers["pinky"] = (12.0, 94.0, 84.0, 35.0)
        thumb_pts = np.array(
            [[-0.36, -0.54, -0.18], [-0.02, -0.70, -0.34], [0.32, -0.78, -0.38]],
            dtype=np.float32,
        )
    elif letter == "X":
        # Index raised and bent into a distinct hook; other fingers curled.
        fingers["index"] = (-4.0, 26.0, 88.0, 68.0)
        thumb_pts = np.array(
            [[-0.44, -0.56, -0.16], [-0.26, -0.74, -0.32], [-0.08, -0.78, -0.36]],
            dtype=np.float32,
        )
    elif letter == "Y":
        # Thumb extended out-left and pinky extended out-right ("shaka" shape).
        fingers["pinky"] = (28.0, 6.0, 5.0, 4.0)
        thumb_pts = np.array(
            [[-0.64, -0.44, -0.06], [-0.94, -0.58, -0.08], [-1.22, -0.72, -0.08]],
            dtype=np.float32,
        )

    # Apply natural per-sample joint jitter so the classifier generalizes smoothly.
    lm[2:5] = thumb_pts + rng.normal(0.0, 0.03, size=(3, 3)).astype(np.float32)

    finger_indices = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    for name, (mcp_i, pip_i, dip_i, tip_i) in finger_indices.items():
        splay, cm, cp, cd = fingers[name]
        pip, dip, tip = _build_finger_chain(
            lm[mcp_i],
            finger_lengths[name],
            splay + float(rng.normal(0.0, 3.0)),
            cm + float(rng.normal(0.0, 5.0)),
            cp + float(rng.normal(0.0, 5.5)),
            cd + float(rng.normal(0.0, 5.0)),
            z_shift=custom_z_shifts[name],
        )
        lm[pip_i], lm[dip_i], lm[tip_i] = pip, dip, tip

    # Apply realistic camera/wrist orientation jitter.
    pitch = hand_rot[0] + float(rng.normal(0.0, 7.0))
    yaw = hand_rot[1] + float(rng.normal(0.0, 8.0))
    roll = hand_rot[2] + float(rng.normal(0.0, 8.0))
    lm = _rotate_3d(lm, pitch, yaw, roll)

    # Place hand into normalized image coordinates [0, 1].
    scale = float(rng.uniform(0.11, 0.20))
    center_x = float(rng.uniform(0.32, 0.68))
    center_y = float(rng.uniform(0.55, 0.82))
    lm = lm * scale
    lm[:, 0] += center_x
    lm[:, 1] += center_y
    lm += rng.normal(0.0, 0.004 * scale, size=lm.shape).astype(np.float32)

    # Mirror 50% of samples so both left-hand and right-hand signers are supported.
    if rng.random() < 0.5:
        lm = mirror_landmarks_x(lm)

    return lm.astype(np.float32)


def _generate_j_trajectory(rng: np.random.Generator) -> np.ndarray:
    """Generate a realistic 2D fingertip path tracing the letter 'J'."""
    direction = -1.0 if rng.random() < 0.5 else 1.0  # Support both hook directions
    height = float(rng.uniform(0.18, 0.36))
    width = height * float(rng.uniform(0.45, 0.85))
    hook_up = height * float(rng.uniform(0.22, 0.45))

    n_down = 12
    n_arc = 14
    x0 = float(rng.uniform(0.35, 0.65))
    y0 = float(rng.uniform(0.22, 0.40))

    # Downward stroke
    t1 = np.linspace(0.0, 1.0, n_down)
    x_down = x0 + direction * (t1 ** 2) * (width * 0.12)
    y_down = y0 + t1 * (height * 0.72)

    # Bottom U/J curve sweeping sideways and slightly upward
    angles = np.linspace(0.0, math.pi * float(rng.uniform(0.85, 1.08)), n_arc)
    cx = x_down[-1] + direction * (width * 0.5)
    cy = y_down[-1]
    rx = width * 0.5
    ry = max(hook_up, height * 0.25)

    x_arc = cx - direction * rx * np.cos(angles)
    y_arc = cy + ry * np.sin(angles) - np.linspace(0.0, hook_up * 0.35, n_arc)

    pts = np.vstack(
        [np.column_stack([x_down, y_down]), np.column_stack([x_arc[1:], y_arc[1:]])]
    )
    pts += rng.normal(0.0, 0.005, size=pts.shape)
    return pts.astype(np.float32)


def _generate_z_trajectory(rng: np.random.Generator) -> np.ndarray:
    """Generate a realistic 2D fingertip path tracing the letter 'Z'."""
    direction = 1.0 if rng.random() < 0.5 else -1.0  # Normal or mirrored Z
    width = float(rng.uniform(0.18, 0.34))
    height = width * float(rng.uniform(0.75, 1.25))
    x0 = float(rng.uniform(0.28, 0.55))
    y0 = float(rng.uniform(0.24, 0.42))

    p0 = np.array([x0, y0], dtype=np.float32)
    p1 = np.array([x0 + direction * width, y0 + float(rng.normal(0.0, 0.02))], dtype=np.float32)
    p2 = np.array([x0 + float(rng.normal(0.0, 0.03)), y0 + height], dtype=np.float32)
    p3 = np.array([x0 + direction * width * float(rng.uniform(0.85, 1.15)), y0 + height + float(rng.normal(0.0, 0.02))], dtype=np.float32)

    seg1 = np.linspace(p0, p1, 9)
    seg2 = np.linspace(p1, p2, 10)[1:]
    seg3 = np.linspace(p2, p3, 9)[1:]
    pts = np.vstack([seg1, seg2, seg3])
    pts += rng.normal(0.0, 0.005, size=pts.shape)
    return pts.astype(np.float32)


def generate_starter_dataset(
    samples_per_letter: int = 120,
    dataset_dir: str = DATASET_DIR,
    seed: int = 42,
) -> None:
    """
    Create a baseline starter dataset in dataset/ for all 26 letters A-Z using
    anatomical 3D hand-landmark poses (static) and fingertip curves (J and Z).

    Students should later record their own real webcam samples with collect_data.py
    and re-run train_model.py to adapt the model to their own hand and camera.
    """
    os.makedirs(dataset_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    print(f"[INFO] Generating starter ASL dataset in: {dataset_dir}")
    for letter in STATIC_LETTERS:
        rows = [
            extract_static_features(_build_static_asl_pose(letter, rng))
            for _ in range(samples_per_letter)
        ]
        write_letter_samples(letter, rows, dataset_dir)

    j_rows = [
        extract_motion_features(_generate_j_trajectory(rng))
        for _ in range(samples_per_letter)
    ]
    z_rows = [
        extract_motion_features(_generate_z_trajectory(rng))
        for _ in range(samples_per_letter)
    ]
    write_letter_samples("J", j_rows, dataset_dir)
    write_letter_samples("Z", z_rows, dataset_dir)

    print(
        f"[DONE] Starter dataset created: {len(ALPHABET)} letters x {samples_per_letter} "
        f"samples = {len(ALPHABET) * samples_per_letter} total rows."
    )


# ---------------------------------------------------------------------------
# Interactive Webcam Data Collector
# ---------------------------------------------------------------------------
def open_webcam(camera_index: int = 0) -> cv2.VideoCapture:
    """Open the webcam safely, trying DirectShow on Windows if default fails."""
    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        return cap

    cap.release()
    if os.name == "nt":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()

    raise RuntimeError(
        f"Could not open webcam (camera index {camera_index}).\n"
        "Please check that your webcam is connected, not used by another program, "
        "and allowed in your system privacy settings."
    )


def _draw_collector_hud(
    frame: np.ndarray,
    letter: str,
    count: int,
    target: int,
    is_recording: bool,
    status_msg: str,
    motion_progress: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Draw a dark-blue & purple beginner-friendly overlay onto the webcam frame."""
    h, w = frame.shape[:2]

    # Top header banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 108), (48, 22, 24), -1)  # Deep dark blue (BGR)
    cv2.rectangle(overlay, (0, h - 54), (w, h), (42, 18, 26), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    kind = "MOTION" if letter in MOTION_LETTERS else "STATIC"
    badge_color = (220, 110, 190) if kind == "MOTION" else (210, 160, 90)
    cv2.putText(
        frame,
        f"Letter: {letter}  [{kind}]",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Samples: {count} / {target}",
        (w - 250, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        badge_color,
        2,
        cv2.LINE_AA,
    )

    hint = ASL_HINTS.get(letter, "")
    cv2.putText(
        frame,
        hint[:82],
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 215, 255),
        1,
        cv2.LINE_AA,
    )

    state_color = (110, 245, 160) if is_recording else (210, 210, 230)
    cv2.putText(
        frame,
        status_msg,
        (16, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        state_color,
        1,
        cv2.LINE_AA,
    )

    if motion_progress is not None:
        cur, tot = motion_progress
        bar_w = int((w - 32) * (cur / max(tot, 1)))
        cv2.rectangle(frame, (16, 114), (w - 16, 126), (70, 50, 90), -1)
        cv2.rectangle(frame, (16, 114), (16 + bar_w, 126), (225, 125, 255), -1)

    controls = "SPACE: Record/Pause | N: Next | P: Prev | R: Reset Letter | Q: Quit"
    cv2.putText(
        frame,
        controls,
        (16, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 235, 255),
        1,
        cv2.LINE_AA,
    )
    return frame


def run_interactive_collector(
    start_letter: str = "A",
    target_samples: int = 100,
    camera_index: int = 0,
    replace_start_letter: bool = False,
) -> None:
    """Launch the interactive OpenCV webcam data collection session."""
    start_letter = start_letter.upper()
    if start_letter not in ALPHABET:
        raise ValueError(f"Invalid letter '{start_letter}'. Choose A-Z.")

    if replace_start_letter:
        clear_letter_samples(start_letter)

    os.makedirs(DATASET_DIR, exist_ok=True)
    cap = open_webcam(camera_index)
    tracker = HandTracker(max_num_hands=1, detection_confidence=0.6)

    letter_idx = ALPHABET.index(start_letter)
    recording = False
    motion_clip_frames = 25
    motion_points: List[Tuple[float, float]] = []
    motion_palms: List[float] = []
    status_msg = "Press SPACE when ready to record."

    print("\n=== ASL Webcam Data Collector Started ===")
    print("Controls inside the webcam window:")
    print("  SPACE : Start / Pause recording (or record one J/Z motion clip)")
    print("  N / P : Next / Previous letter")
    print("  R     : Reset (clear) saved samples for the current letter")
    print("  Q/ESC : Save and quit\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARNING] Failed to read frame from webcam. Stopping.")
                break

            frame = cv2.flip(frame, 1)
            landmarks, _ = tracker.detect(frame)
            if landmarks is not None:
                tracker.draw_landmarks(frame, landmarks)

            letter = ALPHABET[letter_idx]
            is_motion = letter in MOTION_LETTERS
            current_count = count_existing_samples(letter)
            motion_prog = None

            if recording:
                if not is_motion:
                    if landmarks is not None:
                        features = extract_static_features(landmarks)
                        current_count = append_sample(letter, features)
                        status_msg = f"RECORDING '{letter}'... keep moving hand slightly for variety!"
                        if current_count >= target_samples:
                            recording = False
                            status_msg = (
                                f"Reached {target_samples} samples for '{letter}'! Press N for next."
                            )
                    else:
                        status_msg = "RECORDING PAUSED: No hand detected in frame."
                else:
                    # Record a 25-frame fingertip trajectory for J (pinky 20) or Z (index 8).
                    tip_idx = 20 if letter == "J" else 8
                    if landmarks is not None:
                        motion_points.append(
                            (float(landmarks[tip_idx, 0]), float(landmarks[tip_idx, 1]))
                        )
                        motion_palms.append(compute_palm_size(landmarks))
                        draw_motion_trail(frame, motion_points, highlight=False)
                        motion_prog = (len(motion_points), motion_clip_frames)
                        status_msg = (
                            f"TRACING '{letter}' ({len(motion_points)}/{motion_clip_frames})..."
                        )
                        if len(motion_points) >= motion_clip_frames:
                            pts_arr = np.array(motion_points, dtype=np.float32)
                            path_len = float(
                                np.sum(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1))
                            )
                            med_palm = float(np.median(motion_palms))
                            if path_len >= med_palm * 0.75:
                                feat = extract_motion_features(pts_arr)
                                current_count = append_sample(letter, feat)
                                status_msg = (
                                    f"Saved motion clip #{current_count} for '{letter}'! "
                                    "Press SPACE to record another."
                                )
                            else:
                                status_msg = (
                                    f"Movement too small for '{letter}' (not saved). "
                                    "Press SPACE and trace bigger."
                                )
                            motion_points.clear()
                            motion_palms.clear()
                            recording = False
                    else:
                        status_msg = f"Show hand to trace '{letter}'..."

            frame = _draw_collector_hud(
                frame,
                letter,
                current_count,
                target_samples,
                recording,
                status_msg,
                motion_progress=motion_prog,
            )
            cv2.imshow("ASL Dataset Collector (A-Z)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key == 32:  # SPACE
                recording = not recording
                motion_points.clear()
                motion_palms.clear()
                if recording:
                    status_msg = (
                        f"Trace '{letter}' in the air now..."
                        if is_motion
                        else f"Recording '{letter}'..."
                    )
                else:
                    status_msg = "Paused. Press SPACE to resume."
            elif key in (ord("n"), ord("N")):
                letter_idx = (letter_idx + 1) % len(ALPHABET)
                recording = False
                motion_points.clear()
                motion_palms.clear()
                status_msg = f"Switched to '{ALPHABET[letter_idx]}'. Press SPACE to record."
            elif key in (ord("p"), ord("P")):
                letter_idx = (letter_idx - 1) % len(ALPHABET)
                recording = False
                motion_points.clear()
                motion_palms.clear()
                status_msg = f"Switched to '{ALPHABET[letter_idx]}'. Press SPACE to record."
            elif key in (ord("r"), ord("R")):
                clear_letter_samples(letter)
                recording = False
                motion_points.clear()
                motion_palms.clear()
                status_msg = f"Cleared saved samples for '{letter}'. Press SPACE to record fresh data."
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    print_dataset_summary()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect ASL Alphabet (A-Z) hand-landmark data for machine learning."
    )
    parser.add_argument(
        "--letter",
        type=str,
        default="A",
        help="Starting letter A-Z for webcam collection (default: A).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Target number of samples per letter (default: 100).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Clear existing CSV for --letter before recording.",
    )
    parser.add_argument(
        "--generate-starter",
        action="store_true",
        help="Generate the anatomical starter dataset for all 26 letters A-Z.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print sample counts for all 26 letters and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.summary:
        print_dataset_summary()
        return

    if args.generate_starter:
        generate_starter_dataset(samples_per_letter=max(40, args.samples))
        print_dataset_summary()
        return

    try:
        run_interactive_collector(
            start_letter=args.letter,
            target_samples=max(10, args.samples),
            camera_index=args.camera,
            replace_start_letter=args.replace,
        )
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
