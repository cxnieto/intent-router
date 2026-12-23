"""Multinomial logistic regression in NumPy, with calibrated probabilities."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train(x: np.ndarray, y: np.ndarray, classes: int, l2: float = 1e-4, steps: int = 400) -> np.ndarray:
    """Nesterov on the whole batch. Each class weighs the same, no matter how many examples it has."""
    x = np.hstack([x, np.ones((len(x), 1), x.dtype)]).astype(np.float64)
    counts = np.bincount(y, minlength=classes)
    weight = (len(y) / (classes * counts))[y]
    target = np.eye(classes)[y]
    w = momentum = np.zeros((x.shape[1], classes))
    rate = 1 / (0.5 * weight.max() * np.linalg.norm(x, 2) ** 2 / len(x) + l2)
    for step in range(steps):
        ahead = w + (step / (step + 3)) * (w - momentum)
        slope = x.T @ ((softmax(x @ ahead) - target) * weight[:, None]) / len(x) + l2 * ahead
        w, momentum = ahead - rate * slope, w
    return w.astype(np.float32)


def logits(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ w[:-1] + w[-1]


def folds(y: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    """Which part each example belongs to, with every class spread over all of them."""
    rng = np.random.default_rng(seed)
    part = np.empty(len(y), int)
    for c in np.unique(y):
        index = rng.permutation(np.flatnonzero(y == c))
        part[index] = np.arange(len(index)) % k
    return part


def temperature(z: np.ndarray, y: np.ndarray) -> float:
    """The scale that makes the probabilities honest: the one with the lowest log loss on examples not trained on."""
    options = np.geomspace(0.02, 5, 200)
    losses = [-np.log(softmax(z / t)[np.arange(len(y)), y] + 1e-12).mean() for t in options]
    return float(options[int(np.argmin(losses))])


def calibration_error(confidence: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = [abs(confidence[which == b].mean() - right[which == b].mean()) * (which == b).mean() for b in set(which)]
    return float(sum(gaps))
