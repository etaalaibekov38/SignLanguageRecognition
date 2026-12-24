from __future__ import annotations

import math
import os
import pickle
import time
import urllib.request
from collections import Counter, deque
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------------------
# Project paths and alphabet configuration
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
MODEL_PATH = os.path.join(PROJECT_DIR, "model.pkl")
HAND_LANDMARKER_PATH = os.path.join(PROJECT_DIR, "hand_landmarker.task")
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

ALPHABET: List[str] = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MOTION_LETTERS: List[str] = ["J", "Z"]
STATIC_LETTERS: List[str] = [ch for ch in ALPHABET if ch not in MOTION_LETTERS]

STATIC_FEATURE_COUNT = 78
MOTION_SEQUENCE_LENGTH = 20
MOTION_FEATURE_COUNT = 46

# Standard 21-landmark skeleton connections defined by MediaPipe Hands.
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

# Short beginner reference hints matching the standard ASL manual alphabet A-Z.
ASL_HINTS: Dict[str, str] = {
    "A": "Closed fist with thumb resting straight along the side of the index finger.",
    "B": "Four fingers straight up and pressed together; thumb folded across the palm.",
    "C": "Curve all fingers and thumb into an open 'C' shape.",
    "D": "Index finger straight up; thumb and other three fingertips touch in a circle.",
    "E": "All four fingers tightly curled down; thumb tucked horizontally beneath them.",
    "F": "Touch index tip and thumb tip in a circle; raise middle, ring, and pinky up.",
    "G": "Point index finger sideways horizontally with thumb parallel underneath.",
    "H": "Extend index and middle fingers together pointing sideways horizontally.",
    "I": "Raise pinky finger straight up; curl other fingers into a fist.",
    "J": "Motion: Hold 'I' (pinky up) and trace a 'J' curve downward and curving up.",
    "K": "Index up, middle angled outward in a V, thumb pressed up between them.",
    "L": "Index straight up and thumb straight out sideways forming an 'L'.",
    "M": "Tuck thumb under three curled fingers (index, middle, ring).",
    "N": "Tuck thumb under two curled fingers (index, middle).",
    "O": "Curve all fingertips together to touch the thumb tip forming a closed 'O'.",
    "P": "Like 'K' tilted downward: index forward-down, middle straight down.",
    "Q": "Like 'G' tilted downward: index and thumb pointing straight down.",
    "R": "Raise index and middle fingers and cross them tightly together.",
    "S": "Tight closed fist with thumb wrapped horizontally across the front.",
    "T": "Closed fist with thumb tucked between the index and middle fingers.",
    "U": "Raise index and middle fingers straight up pressed tightly together.",
    "V": "Raise index and middle fingers straight up spread apart in a 'V'.",
    "W": "Raise index, middle, and ring fingers spread apart in a 'W'.",
    "X": "Raise index finger bent like a hook; curl other fingers into a fist.",
    "Y": "Extend thumb and pinky outward; curl index, middle, and ring inward.",
    "Z": "Motion: Point index finger and trace a 'Z' zigzag (right, down-left, right).",
}


# ---------------------------------------------------------------------------
# Hand Tracking Wrapper (MediaPipe 1.x Tasks API + legacy Solutions fallback)
# ---------------------------------------------------------------------------
def ensure_hand_landmarker_model(model_path: str = HAND_LANDMARKER_PATH) -> str:
    """Ensure MediaPipe's hand_landmarker.task file exists locally."""
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 100_000:
        return model_path

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    try:
        print(f"[INFO] Downloading MediaPipe hand landmarker model to {model_path}...")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, model_path)
    except Exception as exc:
        raise RuntimeError(
            "Could not find or download 'hand_landmarker.task' needed by MediaPipe 1.x.\n"
            f"Please download it manually from:\n  {HAND_LANDMARKER_URL}\n"
            f"and save it to:\n  {model_path}\n"
            f"Original error: {exc}"
        ) from exc

    if not os.path.isfile(model_path) or os.path.getsize(model_path) <= 100_000:
        raise RuntimeError(
            f"Downloaded hand_landmarker.task at {model_path} appears incomplete."
        )
    return model_path


class HandTracker:
    """
    Real-time 21-landmark hand detector compatible with both MediaPipe 1.x
    (Tasks API) and MediaPipe 0.10.x (legacy mp.solutions.hands).
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.5,
        model_path: str = HAND_LANDMARKER_PATH,
    ) -> None:
        self.backend = ""
        self._legacy_hands = None
        self._landmarker = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.backend = "solutions"
            self._legacy_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
        else:
            self.backend = "tasks"
            resolved_path = ensure_hand_landmarker_model(model_path)
            # Load bytes in Python so non-ASCII Windows paths work reliably.
            with open(resolved_path, "rb") as model_file:
                model_bytes = model_file.read()

            base_options = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        Detect a single hand in a BGR OpenCV frame.

        Returns:
            (landmarks, handedness) where landmarks is a float32 array of shape
            (21, 3) with normalized (x, y, z) coordinates, or (None, None).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.backend == "solutions":
            results = self._legacy_hands.process(frame_rgb)
            if not results.multi_hand_landmarks:
                return None, None
            hand_lm = results.multi_hand_landmarks[0].landmark
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm], dtype=np.float32)
            handedness = "Right"
            if results.multi_handedness:
                handedness = results.multi_handedness[0].classification[0].label
            return coords, handedness

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None, None

        hand_lm = result.hand_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm], dtype=np.float32)
        handedness = "Right"
        if result.handedness and result.handedness[0]:
            handedness = result.handedness[0][0].category_name
        return coords, handedness

    @staticmethod
    def draw_landmarks(
        frame_bgr: np.ndarray,
        landmarks: Optional[np.ndarray],
        line_color: Tuple[int, int, int] = (235, 130, 170),
        point_color: Tuple[int, int, int] = (255, 255, 255),
        tip_color: Tuple[int, int, int] = (255, 215, 90),
    ) -> np.ndarray:
        """Draw the 21 hand landmarks and skeleton connections on a BGR frame."""
        if landmarks is None:
            return frame_bgr

        height, width = frame_bgr.shape[:2]
        pixel_points: List[Tuple[int, int]] = []
        for lm in landmarks:
            px = int(round(float(lm[0]) * width))
            py = int(round(float(lm[1]) * height))
            pixel_points.append((px, py))

        # Draw bones/connections first.
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame_bgr,
                pixel_points[start_idx],
                pixel_points[end_idx],
                line_color,
                2,
                cv2.LINE_AA,
            )

        # Draw joints, highlighting fingertips for clarity.
        fingertip_indices = {4, 8, 12, 16, 20}
        for idx, (px, py) in enumerate(pixel_points):
            if idx in fingertip_indices:
                cv2.circle(frame_bgr, (px, py), 6, tip_color, -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, (px, py), 6, (90, 35, 140), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame_bgr, (px, py), 4, point_color, -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, (px, py), 4, (130, 55, 180), 1, cv2.LINE_AA)

        return frame_bgr

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._legacy_hands is not None:
            self._legacy_hands.close()
            self._legacy_hands = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


# ---------------------------------------------------------------------------
# Feature Extraction (Static Gestures)
# ---------------------------------------------------------------------------
def compute_palm_size(landmarks: np.ndarray) -> float:
    """
    Estimate palm scale as the mean 2D distance from wrist (0) to the four
    finger MCP joints (5, 9, 13, 17). Unlike max fingertip distance, palm scale
    stays consistent whether fingers are open or curled into a fist.
    """
    wrist_xy = landmarks[0, :2]
    mcp_indices = (5, 9, 13, 17)
    dists = [float(np.linalg.norm(landmarks[idx, :2] - wrist_xy)) for idx in mcp_indices]
    return max(float(np.mean(dists)), 1e-6)


def extract_static_features(landmarks: np.ndarray) -> np.ndarray:
    """
    Convert (21, 3) MediaPipe hand landmarks into a 78-element normalized
    feature vector that is invariant to hand position and camera distance.
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(21, 3)
    palm_size = compute_palm_size(lm)

    # 1. Wrist-centered, palm-scaled 3D coordinates (63 features).
    relative = (lm - lm[0]) / palm_size
    coord_features = relative.flatten()

    # 2. Fingertip-to-wrist distances (5 features).
    tip_indices = (4, 8, 12, 16, 20)
    tip_dists = [float(np.linalg.norm(relative[idx, :2])) for idx in tip_indices]

    # 3. Finger extension indicators: tip distance minus middle-joint distance (5 features).
    joint_pairs = ((4, 2), (8, 6), (12, 10), (16, 14), (20, 18))
    ext_ratios = [
        float(np.linalg.norm(relative[tip, :2]) - np.linalg.norm(relative[mid, :2]))
        for tip, mid in joint_pairs
    ]

    # 4. Thumb tip to other four fingertip distances (4 features).
    thumb_tip = relative[4, :2]
    thumb_to_tips = [
        float(np.linalg.norm(thumb_tip - relative[idx, :2])) for idx in (8, 12, 16, 20)
    ]

    # 5. Index tip to middle tip distance (1 feature: helps distinguish U, V, R).
    index_middle_gap = [float(np.linalg.norm(relative[8, :2] - relative[12, :2]))]

    features = np.concatenate(
        [
            coord_features,
            np.array(tip_dists, dtype=np.float32),
            np.array(ext_ratios, dtype=np.float32),
            np.array(thumb_to_tips, dtype=np.float32),
            np.array(index_middle_gap, dtype=np.float32),
        ]
    )
    return features.astype(np.float32)


def mirror_landmarks_x(landmarks: np.ndarray) -> np.ndarray:
    """Mirror hand landmarks horizontally (simulates left/right hand symmetry)."""
    mirrored = np.array(landmarks, dtype=np.float32, copy=True)
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    return mirrored


# ---------------------------------------------------------------------------
# Feature Extraction & Recognition (Dynamic Motion Letters: J and Z)
# ---------------------------------------------------------------------------
def resample_trajectory(
    points_xy: np.ndarray, num_points: int = MOTION_SEQUENCE_LENGTH
) -> np.ndarray:
    """Resample a 2D polyline uniformly along its arc length to num_points points."""
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    if len(pts) == 1:
        return np.repeat(pts, num_points, axis=0)

    diffs = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_lengths = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = float(cum_lengths[-1])

    if total_length < 1e-6:
        return np.repeat(pts[:1], num_points, axis=0)

    target_lengths = np.linspace(0.0, total_length, num_points)
    resampled_x = np.interp(target_lengths, cum_lengths, pts[:, 0])
    resampled_y = np.interp(target_lengths, cum_lengths, pts[:, 1])
    return np.stack([resampled_x, resampled_y], axis=1).astype(np.float32)


def extract_motion_features(points_xy: np.ndarray) -> np.ndarray:
    """
    Convert a 2D fingertip path into a 46-element scale- and position-invariant
    feature vector suitable for Scikit-learn classification (J vs Z vs OTHER).
    """
    resampled = resample_trajectory(points_xy, MOTION_SEQUENCE_LENGTH)
    shifted = resampled - resampled[0]

    min_xy = shifted.min(axis=0)
    max_xy = shifted.max(axis=0)
    width = float(max_xy[0] - min_xy[0])
    height = float(max_xy[1] - min_xy[1])
    extent = max(width, height, 1e-5)

    norm_pts = shifted / extent

    # Total path length and direct start-to-end distance in normalized space.
    segs = np.diff(norm_pts, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    path_len = max(float(np.sum(seg_lens)), 1e-5)
    end_vec = norm_pts[-1] - norm_pts[0]
    direct_dist = float(np.linalg.norm(end_vec))
    straightness = direct_dist / path_len
    aspect_ratio = width / (width + height + 1e-5)

    # Count meaningful horizontal direction reversals (Z has ~2; J has ~0-1).
    dx_vals = segs[:, 0]
    significant_signs = [1 if d > 0.03 else (-1 if d < -0.03 else 0) for d in dx_vals]
    filtered_signs = [s for s in significant_signs if s != 0]
    x_reversals = 0
    for i in range(1, len(filtered_signs)):
        if filtered_signs[i] != filtered_signs[i - 1]:
            x_reversals += 1
    x_reversals_norm = min(x_reversals, 4) / 4.0

    # Upward hook from lowest point (J moves down then hooks up at the end).
    lowest_y = float(np.max(norm_pts[:, 1]))
    end_y = float(norm_pts[-1, 1])
    hook_up_ratio = (lowest_y - end_y) / max(float(np.max(norm_pts[:, 1]) - np.min(norm_pts[:, 1])), 1e-5)

    summary = np.array(
        [
            float(end_vec[0]),
            float(end_vec[1]),
            straightness,
            aspect_ratio,
            x_reversals_norm,
            hook_up_ratio,
        ],
        dtype=np.float32,
    )
    return np.concatenate([norm_pts.flatten(), summary]).astype(np.float32)


def _finger_extended(landmarks: np.ndarray, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    """Return True if a non-thumb finger appears extended away from the wrist."""
    wrist = landmarks[0, :2]
    tip_d = float(np.linalg.norm(landmarks[tip_idx, :2] - wrist))
    pip_d = float(np.linalg.norm(landmarks[pip_idx, :2] - wrist))
    mcp_d = float(np.linalg.norm(landmarks[mcp_idx, :2] - wrist))
    return tip_d > pip_d * 1.12 and tip_d > mcp_d * 1.35


def is_pinky_motion_pose(landmarks: np.ndarray) -> bool:
    """Check whether the hand is in a pinky-up pose (used to trace ASL 'J')."""
    pinky_up = _finger_extended(landmarks, 20, 18, 17)
    index_up = _finger_extended(landmarks, 8, 6, 5)
    middle_up = _finger_extended(landmarks, 12, 10, 9)
    ring_up = _finger_extended(landmarks, 16, 14, 13)
    return pinky_up and not index_up and not middle_up and not ring_up


def is_index_motion_pose(landmarks: np.ndarray) -> bool:
    """Check whether the hand is in an index-pointing pose (used to trace ASL 'Z')."""
    index_up = _finger_extended(landmarks, 8, 6, 5)
    middle_up = _finger_extended(landmarks, 12, 10, 9)
    ring_up = _finger_extended(landmarks, 16, 14, 13)
    pinky_up = _finger_extended(landmarks, 20, 18, 17)
    return index_up and not middle_up and not ring_up and not pinky_up


def verify_j_geometry(points_xy: np.ndarray, palm_size: float) -> Tuple[bool, float]:
    """
    Verify that a 2D pinky trajectory matches the downward-then-curved hook of 'J'.
    Returns (is_valid, geometric_score).
    """
    pts = np.asarray(points_xy, dtype=np.float32)
    if len(pts) < 10:
        return False, 0.0

    path_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if path_len < palm_size * 0.95:
        return False, 0.0

    # Find lowest point (largest y in image coordinates).
    bottom_idx = int(np.argmax(pts[:, 1]))
    if bottom_idx < 3 or bottom_idx > len(pts) - 3:
        return False, 0.0

    start = pts[0]
    bottom = pts[bottom_idx]
    end = pts[-1]

    down_drop = float(bottom[1] - start[1])
    hook_x = abs(float(end[0] - bottom[0]))
    hook_up = float(bottom[1] - end[1])

    # Must move noticeably downward first, then sweep sideways and slightly upward.
    if down_drop < palm_size * 0.40:
        return False, 0.0
    if hook_x < palm_size * 0.25:
        return False, 0.0
    if hook_up < palm_size * 0.12:
        return False, 0.0

    # Ensure it is not a Z-like multi-reversal zigzag.
    resampled = resample_trajectory(pts, 12)
    dx = np.diff(resampled[:, 0])
    signs = [1 if v > palm_size * 0.04 else (-1 if v < -palm_size * 0.04 else 0) for v in dx]
    signs = [s for s in signs if s != 0]
    reversals = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
    if reversals >= 2:
        return False, 0.0

    score = min(
        0.95,
        0.65
        + 0.10 * min(down_drop / (palm_size * 0.8), 1.0)
        + 0.10 * min(hook_x / (palm_size * 0.5), 1.0)
        + 0.10 * min(hook_up / (palm_size * 0.3), 1.0),
    )
    return True, float(score)


def verify_z_geometry(points_xy: np.ndarray, palm_size: float) -> Tuple[bool, float]:
    """
    Verify that a 2D index-finger trajectory forms a 3-stroke 'Z' zigzag
    (horizontal -> diagonal down-back -> horizontal), supporting both normal
    and mirrored left/right drawing directions.
    """
    pts = np.asarray(points_xy, dtype=np.float32)
    if len(pts) < 12:
        return False, 0.0

    path_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if path_len < palm_size * 1.45:
        return False, 0.0

    # Resample to 16 points and search for two corner indices (c1, c2) forming
    # three strokes: [0..c1] horizontal, [c1..c2] diagonal down-back, [c2..15] horizontal.
    rp = resample_trajectory(pts, 16)
    best_score = 0.0

    for c1 in range(3, 8):
        for c2 in range(c1 + 3, 13):
            v1 = rp[c1] - rp[0]
            v2 = rp[c2] - rp[c1]
            v3 = rp[-1] - rp[c2]

            dx1, dy1 = float(v1[0]), float(v1[1])
            dx2, dy2 = float(v2[0]), float(v2[1])
            dx3, dy3 = float(v3[0]), float(v3[1])

            # Strokes 1 and 3 must move in the same horizontal direction; stroke 2 reverses.
            if abs(dx1) < palm_size * 0.30 or abs(dx3) < palm_size * 0.30:
                continue
            if dx1 * dx3 <= 0:
                continue
            if dx1 * dx2 >= 0 or abs(dx2) < palm_size * 0.25:
                continue

            # Middle diagonal stroke must move downward (positive y).
            if dy2 < palm_size * 0.30:
                continue

            # Top and bottom strokes should be predominantly horizontal.
            if abs(dy1) > abs(dx1) * 0.60 or abs(dy3) > abs(dx3) * 0.60:
                continue

            # Measure how cleanly the 3 straight segments match the actual path.
            seg_sum = float(
                np.linalg.norm(v1) + np.linalg.norm(v2) + np.linalg.norm(v3)
            )
            fit_ratio = seg_sum / max(path_len, 1e-5)
            if fit_ratio < 0.65:
                continue

            horiz_quality = 1.0 - 0.5 * (
                abs(dy1) / max(abs(dx1), 1e-5) + abs(dy3) / max(abs(dx3), 1e-5)
            )
            score = min(0.96, 0.55 + 0.25 * min(fit_ratio, 1.0) + 0.16 * max(horiz_quality, 0.0))
            if score > best_score:
                best_score = score

    return (best_score >= 0.70), float(best_score)


class MotionGestureRecognizer:
    """
    Tracks pinky-tip (J) and index-tip (Z) movement across live webcam frames.
    Combines the trained Scikit-learn motion classifier with geometric path
    verification so stationary letters (like I or D) do not falsely trigger J/Z.
    """

    def __init__(
        self,
        motion_model=None,
        max_frames: int = 36,
        hold_seconds: float = 1.6,
        min_ml_confidence: float = 0.58,
    ) -> None:
        self.motion_model = motion_model
        self.max_frames = max_frames
        self.hold_seconds = hold_seconds
        self.min_ml_confidence = min_ml_confidence

        self.pinky_trail: deque = deque(maxlen=max_frames)
        self.index_trail: deque = deque(maxlen=max_frames)
        self._last_pinky_seen = 0.0
        self._last_index_seen = 0.0

        self._active_letter: Optional[str] = None
        self._active_confidence: float = 0.0
        self._hold_until: float = 0.0
        self._last_trail_for_draw: List[Tuple[float, float]] = []

    def reset(self) -> None:
        """Clear motion history buffers."""
        self.pinky_trail.clear()
        self.index_trail.clear()
        self._last_trail_for_draw = []

    def set_motion_model(self, motion_model) -> None:
        """Update the Scikit-learn motion classifier."""
        self.motion_model = motion_model

    def _ml_predict_motion(self, pts: np.ndarray, expected_letter: str) -> Optional[float]:
        """Run the trained motion classifier and return probability for expected_letter."""
        if self.motion_model is None:
            return None
        features = extract_motion_features(pts).reshape(1, -1)
        probs = self.motion_model.predict_proba(features)[0]
        classes = list(self.motion_model.classes_)
        if expected_letter not in classes:
            return None
        return float(probs[classes.index(expected_letter)])

    def update(
        self, landmarks: Optional[np.ndarray], now: Optional[float] = None
    ) -> Tuple[Optional[str], float, List[Tuple[float, float]]]:
        """
        Update motion buffers with the current frame's landmarks.

        Returns:
            (letter, confidence, trail_points_normalized)
            where letter is 'J', 'Z', or None if no motion gesture is active.
        """
        now = time.time() if now is None else now

        # Keep displaying a recently completed J or Z long enough for the user to see/add it.
        if self._active_letter is not None and now < self._hold_until:
            return self._active_letter, self._active_confidence, self._last_trail_for_draw

        if self._active_letter is not None and now >= self._hold_until:
            self._active_letter = None
            self._active_confidence = 0.0
            self._last_trail_for_draw = []

        if landmarks is None:
            if now - self._last_pinky_seen > 0.45:
                self.pinky_trail.clear()
            if now - self._last_index_seen > 0.45:
                self.index_trail.clear()
            return None, 0.0, []

        palm_size = compute_palm_size(landmarks)
        active_trail: List[Tuple[float, float]] = []

        # Track pinky tip when hand is in the 'I'/'J' posture.
        if is_pinky_motion_pose(landmarks):
            pt = (float(landmarks[20, 0]), float(landmarks[20, 1]), palm_size)
            self.pinky_trail.append(pt)
            self._last_pinky_seen = now
            active_trail = [(p[0], p[1]) for p in self.pinky_trail]
        elif now - self._last_pinky_seen > 0.35:
            self.pinky_trail.clear()

        # Track index tip when hand is in the pointing/'Z' posture.
        if is_index_motion_pose(landmarks):
            pt = (float(landmarks[8, 0]), float(landmarks[8, 1]), palm_size)
            self.index_trail.append(pt)
            self._last_index_seen = now
            active_trail = [(p[0], p[1]) for p in self.index_trail]
        elif now - self._last_index_seen > 0.35:
            self.index_trail.clear()

        # Check for completed 'J' gesture across full and recent sub-windows.
        if len(self.pinky_trail) >= 12:
            raw_pts = np.array([[p[0], p[1]] for p in self.pinky_trail], dtype=np.float32)
            med_palm = float(np.median([p[2] for p in self.pinky_trail]))
            for start_idx in (0, max(0, len(raw_pts) - 22)):
                window = raw_pts[start_idx:]
                geo_ok, geo_score = verify_j_geometry(window, med_palm)
                if geo_ok:
                    ml_prob = self._ml_predict_motion(window, "J")
                    if ml_prob is None or ml_prob >= self.min_ml_confidence:
                        confidence = (
                            0.65 * ml_prob + 0.35 * geo_score
                            if ml_prob is not None
                            else geo_score
                        )
                        self._active_letter = "J"
                        self._active_confidence = float(min(confidence, 0.98))
                        self._hold_until = now + self.hold_seconds
                        self._last_trail_for_draw = [(float(p[0]), float(p[1])) for p in window]
                        self.pinky_trail.clear()
                        return self._active_letter, self._active_confidence, self._last_trail_for_draw

        # Check for completed 'Z' gesture across full and recent sub-windows.
        if len(self.index_trail) >= 14:
            raw_pts = np.array([[p[0], p[1]] for p in self.index_trail], dtype=np.float32)
            med_palm = float(np.median([p[2] for p in self.index_trail]))
            for start_idx in (0, max(0, len(raw_pts) - 26)):
                window = raw_pts[start_idx:]
                geo_ok, geo_score = verify_z_geometry(window, med_palm)
                if geo_ok:
                    ml_prob = self._ml_predict_motion(window, "Z")
                    if ml_prob is None or ml_prob >= self.min_ml_confidence:
                        confidence = (
                            0.65 * ml_prob + 0.35 * geo_score
                            if ml_prob is not None
                            else geo_score
                        )
                        self._active_letter = "Z"
                        self._active_confidence = float(min(confidence, 0.98))
                        self._hold_until = now + self.hold_seconds
                        self._last_trail_for_draw = [(float(p[0]), float(p[1])) for p in window]
                        self.index_trail.clear()
                        return self._active_letter, self._active_confidence, self._last_trail_for_draw

        return None, 0.0, active_trail


def draw_motion_trail(
    frame_bgr: np.ndarray,
    trail_norm: List[Tuple[float, float]],
    highlight: bool = False,
) -> np.ndarray:
    """Draw a glowing motion trail on the webcam frame for J and Z gestures."""
    if len(trail_norm) < 2:
        return frame_bgr

    height, width = frame_bgr.shape[:2]
    pixel_pts = [
        (int(round(x * width)), int(round(y * height))) for x, y in trail_norm
    ]
    total = len(pixel_pts)
    for idx in range(1, total):
        ratio = idx / total
        thickness = max(2, int(2 + 4 * ratio))
        if highlight:
            color = (120, 245, 190)  # Mint glow when J or Z is confirmed
        else:
            color = (int(255 * ratio), int(120 + 100 * ratio), 255)  # Purple-pink trail
        cv2.line(frame_bgr, pixel_pts[idx - 1], pixel_pts[idx], color, thickness, cv2.LINE_AA)
    return frame_bgr


# ---------------------------------------------------------------------------
# Prediction Smoothing & Model Persistence
# ---------------------------------------------------------------------------
class PredictionSmoother:
    """
    Smooths frame-by-frame static predictions using a short sliding window so
    the displayed letter stays stable instead of flickering.
    """

    def __init__(self, window_size: int = 7) -> None:
        self.history: deque = deque(maxlen=window_size)

    def clear(self) -> None:
        self.history.clear()

    def update(self, letter: str, confidence: float) -> Tuple[str, float]:
        self.history.append((letter, confidence))
        counts = Counter(item[0] for item in self.history)
        best_letter = counts.most_common(1)[0][0]
        matching_confs = [conf for lbl, conf in self.history if lbl == best_letter]
        avg_conf = float(np.mean(matching_confs))
        return best_letter, avg_conf


def save_model_bundle(bundle: dict, path: str = MODEL_PATH) -> None:
    """Save the trained Scikit-learn model bundle to disk using pickle."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as file_obj:
        pickle.dump(bundle, file_obj)


def load_model_bundle(path: str = MODEL_PATH) -> dict:
    """
    Load the trained model bundle from model.pkl.

    Raises:
        FileNotFoundError: if model.pkl does not exist yet.
        ValueError: if the file is corrupted or has an unexpected format.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Model file not found at: {path}\n"
            "Please collect training data (collect_data.py) and run train_model.py first."
        )

    try:
        with open(path, "rb") as file_obj:
            bundle = pickle.load(file_obj)
    except Exception as exc:
        raise ValueError(
            f"Could not read model file '{path}'. It may be corrupted or created "
            f"with an incompatible library version. Re-run train_model.py. Error: {exc}"
        ) from exc

    if not isinstance(bundle, dict) or "static_model" not in bundle:
        raise ValueError(
            f"Model file '{path}' does not have the expected format. "
            "Please re-run train_model.py to rebuild model.pkl."
        )
    return bundle
