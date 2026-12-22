"""Normal-patch memory bank with a cosine nearest-neighbour index."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors

EMBEDDINGS_FILE = "memory_bank.npy"
INDEX_FILE = "nn_index.joblib"
METADATA_FILE = "metadata.json"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def allocate_quotas(available: list[int], max_patches: int, rng: np.random.Generator) -> np.ndarray:
    """Split ``max_patches`` as evenly as possible across images.

    Each image gets ``max_patches // n`` patches; the remainder goes to a
    seeded random subset of images. If some image has fewer patches than
    its quota the spare capacity is handed to images that still have room.
    """
    counts = np.asarray(available, dtype=int)
    if counts.sum() <= max_patches:
        return counts.copy()
    n = len(counts)
    quotas = np.full(n, max_patches // n)
    quotas[rng.choice(n, max_patches % n, replace=False)] += 1
    quotas = np.minimum(quotas, counts)
    while (deficit := max_patches - quotas.sum()) > 0:
        room = np.flatnonzero(quotas < counts)
        give = rng.choice(room, min(deficit, len(room)), replace=False)
        quotas[give] += 1
    return quotas


def sample_patches(
    per_image: list[np.ndarray], max_patches: int, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically sample up to ``max_patches`` rows spread across images.

    ``per_image[i]`` is an ``(P_i, C)`` array of image ``i``'s patch embeddings.
    Returns the stacked sample and statistics describing it.
    """
    if not per_image:
        raise ValueError("no patch embeddings supplied")
    rng = np.random.default_rng(seed)
    quotas = allocate_quotas([len(p) for p in per_image], max_patches, rng)
    chosen = [p[np.sort(rng.choice(len(p), q, replace=False))] for p, q in zip(per_image, quotas) if q > 0]
    stats = {
        "max_patches": int(max_patches),
        "seed": int(seed),
        "available_patches": int(sum(len(p) for p in per_image)),
        "num_patches": int(quotas.sum()),
        "num_images": len(per_image),
        "num_source_images": int((quotas > 0).sum()),
        "patches_per_image_min": int(quotas.min()),
        "patches_per_image_max": int(quotas.max()),
    }
    return np.concatenate(chosen).astype(np.float32), stats


@dataclass
class MemoryBank:
    """L2-normalized normal embeddings plus a fitted cosine NN index."""

    embeddings: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    index: NearestNeighbors | None = None

    def __post_init__(self) -> None:
        self.embeddings = _l2_normalize(np.asarray(self.embeddings, dtype=np.float32))
        if self.index is None:
            self.index = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
            self.index.fit(self.embeddings)

    @classmethod
    def from_patches(
        cls, per_image: list[np.ndarray], max_patches: int, seed: int, metadata: dict[str, Any] | None = None
    ) -> "MemoryBank":
        """Sample patches from normal images and fit the index."""
        embeddings, stats = sample_patches(per_image, max_patches, seed)
        meta = dict(metadata or {})
        meta["sampling"] = stats
        meta["feature_dim"] = int(embeddings.shape[1])
        return cls(embeddings, meta)

    @property
    def size_bytes(self) -> int:
        return int(self.embeddings.nbytes)

    def query(self, patches: np.ndarray) -> np.ndarray:
        """Cosine distance from each query patch to its nearest normal patch."""
        if patches.ndim != 2 or patches.shape[1] != self.embeddings.shape[1]:
            raise ValueError(f"query shape {patches.shape} incompatible with bank {self.embeddings.shape}")
        distances, _ = self.index.kneighbors(_l2_normalize(patches.astype(np.float32)), n_neighbors=1)
        return np.clip(distances[:, 0], 0.0, None)

    def save(self, directory: Path) -> None:
        """Write embeddings (.npy), the NN index (joblib) and metadata (JSON)."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / EMBEDDINGS_FILE, self.embeddings)
        joblib.dump(self.index, directory / INDEX_FILE)
        meta = {**self.metadata, "num_patches": int(len(self.embeddings)), "size_bytes": self.size_bytes}
        (directory / METADATA_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "MemoryBank":
        """Load a bank saved with :meth:`save`, checking the files agree."""
        embeddings = np.load(directory / EMBEDDINGS_FILE)
        index = joblib.load(directory / INDEX_FILE)
        metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
        if index.n_samples_fit_ != len(embeddings):
            raise ValueError(f"index in {directory} does not match embeddings")
        return cls(embeddings, metadata, index)
