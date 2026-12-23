"""Runs a known action when it is sure, and leaves the rest to the language model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import classifier
from .features import Embed, Features

OTHER = "other"
ALWAYS_CONFIRM = frozenset({"power_off", "restart", "sleep_lock", "close_app"})
MAX_WRONG = 0.02


@dataclass(frozen=True)
class Decision:
    intent: str
    confidence: float
    to_llm: bool
    confirm: bool


class Router:
    def __init__(self, features: Features, weights: np.ndarray, labels: list[str], scale: float, threshold: float):
        self.features, self.weights, self.labels = features, weights, labels
        self.scale, self.threshold = scale, threshold

    @classmethod
    def train(cls, rows: list[dict], kind: str = "meaning", embed: Embed | None = None, l2: float = 1e-4) -> Router:
        """The scale and the threshold come from cross-validation, so the test set stays unseen until the end."""
        labels = sorted({r["intent"] for r in rows})
        texts, y = [r["text"] for r in rows], np.array([labels.index(r["intent"]) for r in rows])
        part, z = classifier.folds(y), np.zeros((len(y), len(labels)))
        for k in range(part.max() + 1):
            f = Features(kind, embed)
            x = f.fit([t for t, p in zip(texts, part, strict=True) if p != k])
            w = classifier.train(x, y[part != k], len(labels), l2)
            z[part == k] = classifier.logits(w, f([t for t, p in zip(texts, part, strict=True) if p == k]))
        scale = classifier.temperature(z, y)
        features = Features(kind, embed)
        weights = classifier.train(features.fit(texts), y, len(labels), l2)
        router = cls(features, weights, labels, scale, 0.0)
        router.threshold = router._threshold(classifier.softmax(z / scale), y)
        router.cv_accuracy = float((z.argmax(1) == y).mean())
        return router

    def _threshold(self, p: np.ndarray, y: np.ndarray) -> float:
        """The lowest confidence at which wrong actions stay under MAX_WRONG of all the phrases."""
        guess, confidence = p.argmax(1), p.max(1)
        wrong = (guess != y) & (guess != self.labels.index(OTHER))
        for t in range(20, 100):
            if (wrong & (confidence >= t / 100)).mean() <= MAX_WRONG:
                return t / 100
        return 1.0

    def probabilities(self, texts: list[str]) -> np.ndarray:
        return classifier.softmax(classifier.logits(self.weights, self.features(texts)) / self.scale)

    def route(self, text: str) -> Decision:
        return self.route_many([text])[0]

    def route_many(self, texts: list[str]) -> list[Decision]:
        out = []
        if not texts:
            return out
        for p in self.probabilities(texts):
            best = int(p.argmax())
            intent, confidence = self.labels[best], float(p[best])
            to_llm = intent == OTHER or confidence < self.threshold
            out.append(Decision(intent, confidence, to_llm, not to_llm and intent in ALWAYS_CONFIRM))
        return out

    def save(self, path: str | Path) -> None:
        mean = self.features.mean
        meta = {"labels": self.labels, "scale": self.scale, "threshold": self.threshold, "kind": self.features.kind}
        np.savez_compressed(
            path,
            weights=self.weights.astype(np.float16),
            mean=np.zeros(0) if mean is None else mean,
            meta=json.dumps(meta),
        )

    @classmethod
    def load(cls, path: str | Path, embed: Embed | None = None) -> Router:
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            features = Features(meta["kind"], embed)
            features.mean = data["mean"]
            return cls(features, data["weights"].astype(np.float32), meta["labels"], meta["scale"], meta["threshold"])


def read(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]
