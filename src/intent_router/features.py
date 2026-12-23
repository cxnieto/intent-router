"""Two views of a phrase: what it means (embedding) and how it is written (pieces of words)."""

from __future__ import annotations

import unicodedata
import zlib
from collections.abc import Callable

import numpy as np

BUCKETS = 2048
Embed = Callable[[list[str]], np.ndarray]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    kept = "".join(c if c.isalnum() else " " for c in text if not unicodedata.combining(c))
    return " ".join(kept.split())


def pieces(text: str) -> np.ndarray:
    row = np.zeros(BUCKETS, np.float32)
    words = normalize(text).split()
    if not words:
        return row
    grams = [f"{a} {b}" for a, b in zip(["^", *words], [*words, "$"], strict=True)] + words
    for word in words:
        padded = f"<{word}>"
        grams += [padded[i : i + n] for n in (3, 4) for i in range(len(padded) - n + 1)]
    for gram in grams:
        row[zlib.crc32(gram.encode()) % BUCKETS] += 1
    size = np.linalg.norm(row)
    return row / size if size else row


class Features:
    def __init__(self, kind: str, embed: Embed | None = None):
        self.kind, self.embed = kind, embed
        self.mean: np.ndarray | None = None

    def fit(self, texts: list[str]) -> np.ndarray:
        if self.kind != "pieces":
            self.mean = self.embed(texts).mean(0)
        return self(texts)

    def __call__(self, texts: list[str]) -> np.ndarray:
        parts = []
        if self.kind != "pieces":
            centered = self.embed(texts) - self.mean
            parts.append(centered / np.linalg.norm(centered, axis=1, keepdims=True))
        if self.kind != "meaning":
            parts.append(np.stack([pieces(t) for t in texts]))
        return np.concatenate(parts, axis=1)
