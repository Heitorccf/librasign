# -*- coding: utf-8 -*-
"""Feature extraction shared by training and real-time prediction."""

from __future__ import annotations

import numpy as np


LANDMARK_COUNT = 21
COORDS_PER_LANDMARK = 3
RAW_FEATURE_COUNT = LANDMARK_COUNT * COORDS_PER_LANDMARK
FEATURE_VERSION = "geometric-v2"

PAIRWISE_INDEXES = tuple(
    (i, j) for i in range(LANDMARK_COUNT) for j in range(i + 1, LANDMARK_COUNT)
)

ANGLE_TRIPLETS = (
    (1, 2, 3),
    (2, 3, 4),
    (0, 1, 2),
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)


def normalize_landmarks(data: np.ndarray) -> np.ndarray:
    """Normalize raw MediaPipe landmarks to be invariant to position and scale."""
    arr = np.asarray(data, dtype=np.float32)
    single_sample = arr.ndim == 1

    if arr.size % RAW_FEATURE_COUNT != 0:
        raise ValueError(
            f"Expected landmark rows with {RAW_FEATURE_COUNT} values, got {arr.size}"
        )

    landmarks = arr.reshape((-1, LANDMARK_COUNT, COORDS_PER_LANDMARK))
    wrist = landmarks[:, 0:1, :]
    relative = landmarks - wrist

    scale = np.linalg.norm(relative[:, 9, :], axis=1)
    scale = np.where(scale < 1e-6, 1.0, scale)
    normalized = relative / scale[:, None, None]

    if single_sample:
        return normalized[0]
    return normalized


def features_from_normalized_landmarks(normalized_landmarks: np.ndarray) -> np.ndarray:
    """Build classifier features from normalized 21x3 landmarks."""
    landmarks = np.asarray(normalized_landmarks, dtype=np.float32)
    single_sample = landmarks.ndim == 2
    landmarks = landmarks.reshape((-1, LANDMARK_COUNT, COORDS_PER_LANDMARK))

    coords = landmarks.reshape((landmarks.shape[0], RAW_FEATURE_COUNT))

    pair_a = np.array([a for a, _ in PAIRWISE_INDEXES], dtype=np.int32)
    pair_b = np.array([b for _, b in PAIRWISE_INDEXES], dtype=np.int32)
    distances = np.linalg.norm(landmarks[:, pair_a, :] - landmarks[:, pair_b, :], axis=2)

    angles = np.column_stack(
        [_angle(landmarks[:, a, :], landmarks[:, b, :], landmarks[:, c, :]) for a, b, c in ANGLE_TRIPLETS]
    )

    features = np.hstack((coords, distances, angles)).astype(np.float32)
    if single_sample:
        return features[0]
    return features


def extract_landmark_features(raw_landmarks: np.ndarray) -> np.ndarray:
    """Convert raw 63-value MediaPipe landmarks into model-ready features."""
    normalized = normalize_landmarks(raw_landmarks)
    return features_from_normalized_landmarks(normalized)


def augment_normalized_landmarks(
    normalized_landmarks: np.ndarray,
    copies: int,
    noise_std: float,
    random_state: int,
) -> np.ndarray:
    """Create small landmark perturbations for the training split only."""
    if copies <= 0:
        return np.empty((0, LANDMARK_COUNT, COORDS_PER_LANDMARK), dtype=np.float32)

    landmarks = np.asarray(normalized_landmarks, dtype=np.float32).reshape(
        (-1, LANDMARK_COUNT, COORDS_PER_LANDMARK)
    )
    rng = np.random.default_rng(random_state)
    augmented = []

    for _ in range(copies):
        noise = rng.normal(0.0, noise_std, size=landmarks.shape).astype(np.float32)
        sample = landmarks + noise
        sample[:, 0, :] = 0.0
        augmented.append(sample)

    return np.vstack(augmented)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    denom = np.where(denom < 1e-6, 1.0, denom)
    cosine = np.sum(ba * bc, axis=1) / denom
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.arccos(cosine)
