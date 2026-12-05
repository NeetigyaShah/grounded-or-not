"""Pinned CPU models. Inference reads local files and never downloads weights."""

import hashlib
import json
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen


MODELS = {
    "nli": (
        "cross-encoder/nli-deberta-v3-xsmall",
        "a150876415327c80daeff35ca6f68f5ed8cf5c24",
        "model_quint8_avx2.onnx",
        "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337",
    ),
    "embed": (
        "Xenova/all-MiniLM-L6-v2",
        "751bff37182d3f1213fa05d7196b954e230abad9",
        "model_quantized.onnx",
        "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    ),
}


def cache_dir() -> Path:
    default = Path.home() / ".cache" / "grounded-or-not"
    return Path(os.environ.get("POLICY_CHECKER_MODEL_DIR", default)).expanduser().resolve()


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def install_models(root: Path) -> None:
    for name, (repo, revision, weights, digest) in MODELS.items():
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ("config.json", "tokenizer.json", f"onnx/{weights}"):
            target = directory / Path(filename).name
            verify = filename.endswith(".onnx")
            if target.is_file() and (not verify or _sha256(target) == digest):
                continue
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                staged = Path(scratch) / target.name
                with urlopen(url, timeout=60) as remote, staged.open("wb") as local:
                    shutil.copyfileobj(remote, local)
                if verify and _sha256(staged) != digest:
                    raise ValueError(f"Checksum failed for {repo}/{filename}")
                staged.replace(target)


class _OnnxModel:
    def __init__(self, directory: Path, weights: str, length: int):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all((directory / name).is_file() for name in (weights, "tokenizer.json")):
            raise ValueError("Local models are missing. Run python -m policy_checker --setup.")
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=length)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / weights), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {item.name for item in self.session.get_inputs()}

    def run(self, items):
        tokens = self.tokenizer.encode_batch(items)
        columns = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        feed = {
            name: self.np.asarray([getattr(row, field) for row in tokens], dtype=self.np.int64)
            for name, field in columns.items()
            if name in self.inputs
        }
        return self.session.run(None, feed)[0], tokens


class LocalModels:
    def __init__(self, root: Path):
        self.nli = _OnnxModel(root / "nli", MODELS["nli"][2], 512)
        self.embedder = _OnnxModel(root / "embed", MODELS["embed"][2], 256)
        configuration = json.loads((root / "nli" / "config.json").read_text(encoding="utf-8"))
        self.labels = [configuration["id2label"][str(index)].lower() for index in range(3)]

    def embed(self, items: list[str]):
        np = self.embedder.np
        vectors = []
        for start in range(0, len(items), 16):
            hidden, tokens = self.embedder.run(items[start:start + 16])
            mask = np.asarray([row.attention_mask for row in tokens])[..., None]
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            vectors.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.concatenate(vectors)

    def score(self, pairs: list[tuple[str, str]]) -> list[dict[str, float] | None]:
        """Each pair is (policy premise, answer hypothesis)."""
        np = self.nli.np
        scores = []
        for start in range(0, len(pairs), 12):
            logits, tokens = self.nli.run(pairs[start:start + 12])
            normalized = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities = normalized / normalized.sum(axis=1, keepdims=True)
            scores.extend(
                None if token.overflowing else dict(zip(self.labels, map(float, row)))
                for token, row in zip(tokens, probabilities)
            )
        return scores


@lru_cache(maxsize=2)
def load_models(root: Path) -> LocalModels:
    return LocalModels(root)
