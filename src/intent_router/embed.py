"""multilingual-e5-small on ONNX Runtime. Runs on CPU and puts Spanish and English in the same space."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

REPO = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main"
FILES = {
    "model_quantized.onnx": (
        "onnx/model_quantized.onnx",
        "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    ),
    "tokenizer.json": ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}


def model_dir() -> Path:
    return Path(
        os.environ.get("INTENT_ROUTER_MODEL", Path.home() / ".cache" / "intent-router" / "multilingual-e5-small")
    )


def download(target: Path | None = None) -> Path:
    target = target or model_dir()
    target.mkdir(parents=True, exist_ok=True)
    for name, (remote, sha) in FILES.items():
        path = target / name
        if path.exists():
            continue
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{REPO}/{remote}", part)
        found = hashlib.sha256(part.read_bytes()).hexdigest()
        if found != sha:
            part.unlink()
            raise RuntimeError(f"{name}: unexpected checksum {found}")
        part.replace(path)
    return target


class E5:
    name = "multilingual-e5-small"

    def __init__(self, path: Path | None = None):
        import onnxruntime
        from tokenizers import Tokenizer

        folder = download(path)
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(512)
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self._session = onnxruntime.InferenceSession(
            str(folder / "model_quantized.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self._run([f"query: {t}" for t in texts])

    def _run(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            encoded = self._tokenizer.encode_batch(texts[i : i + batch])
            ids = np.array([e.ids for e in encoded], np.int64)
            mask = np.array([e.attention_mask for e in encoded], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            weights = mask[..., None].astype(np.float32)
            mean = (hidden * weights).sum(1) / weights.sum(1)
            out.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
        return np.concatenate(out).astype(np.float32)
