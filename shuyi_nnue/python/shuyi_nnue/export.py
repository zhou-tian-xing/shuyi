"""Read and write SHUYINUE model files -- the mirror of `src/net.cpp`.

    header  64 bytes, little endian
    arrays  codebook int16, cell policy int16, per-number policy int16,
            value head float32

Why a numpy reference forward lives here: the C++ side is the thing that must be
fast, the Python side is the thing that must be *checkable*.  `numpy_forward`
reproduces the C++ forward arithmetic (int16 dot products, float32 head) so
`tests/test_parity.py` can compare the two without needing torch or a GPU.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import patterns
from .patterns import CELLS, CODEBOOK_SIZE, CELL_GROUP

MAGIC = b"SHUYINUE"
VERSION = 1
HEADER_SIZE = 64
FEATURE_SCALE = 32.0
POLICY_SCALE = 1024.0


def _binom() -> np.ndarray:
    return patterns.BINOM


@dataclass
class Arrays:
    codebook: np.ndarray      # (CODEBOOK_SIZE, C) int16
    cell_w: np.ndarray        # (C,) int16
    cell_b: float
    num_w: np.ndarray         # (9, C) int16
    num_b: np.ndarray         # (9,) float32
    num_g: np.ndarray         # (9, K) float32
    v_w1: np.ndarray          # (H1, 10C+K) float32
    v_b1: np.ndarray          # (H1,)
    v_w2: np.ndarray          # (H2, H1)
    v_b2: np.ndarray          # (H2,)
    v_w3: np.ndarray          # (H2,)
    v_b3: float
    v_w4: np.ndarray          # (H2,)
    v_b4: float

    @property
    def channels(self) -> int:
        return self.codebook.shape[1]


def quantize_codebook(weights: np.ndarray) -> np.ndarray:
    # int16 holds +-32767; the feature scale is 32, so real values must stay
    # within +-900 for the int32 accumulators to stay exact.
    return np.clip(np.rint(weights.astype(np.float64) * FEATURE_SCALE), -30000, 30000).astype(np.int16)


def quantize_policy(weights: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(weights.astype(np.float64) * POLICY_SCALE), -30000, 30000).astype(np.int16)


def write_model(path: str | Path, arrays: Arrays) -> None:
    channels = arrays.codebook.shape[1]
    hidden1 = arrays.v_w1.shape[0]
    hidden2 = arrays.v_w2.shape[0]
    globals_dim = arrays.num_g.shape[1]
    value_input = arrays.v_w1.shape[1]
    assert arrays.codebook.shape[0] == CODEBOOK_SIZE, "codebook size mismatch"
    assert value_input == 10 * channels + globals_dim, "value head input width mismatch"
    header = struct.pack(
        "<8sIIIIIIIIffIIQ",
        MAGIC, VERSION, channels, CODEBOOK_SIZE, 9, hidden1, hidden2, globals_dim,
        1, FEATURE_SCALE, FEATURE_SCALE * POLICY_SCALE, 0, 0, 0,
    )
    assert len(header) == HEADER_SIZE
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(np.ascontiguousarray(arrays.codebook, dtype=np.int16).tobytes())
        handle.write(np.ascontiguousarray(arrays.cell_w, dtype=np.int16).tobytes())
        handle.write(struct.pack("<f", float(arrays.cell_b)))
        handle.write(np.ascontiguousarray(arrays.num_w, dtype=np.int16).tobytes())
        handle.write(np.ascontiguousarray(arrays.num_b, dtype=np.float32).tobytes())
        handle.write(np.ascontiguousarray(arrays.num_g, dtype=np.float32).tobytes())
        handle.write(np.ascontiguousarray(arrays.v_w1, dtype=np.float32).tobytes())
        handle.write(np.ascontiguousarray(arrays.v_b1, dtype=np.float32).tobytes())
        handle.write(np.ascontiguousarray(arrays.v_w2, dtype=np.float32).tobytes())
        handle.write(np.ascontiguousarray(arrays.v_b2, dtype=np.float32).tobytes())
        handle.write(np.ascontiguousarray(arrays.v_w3, dtype=np.float32).tobytes())
        handle.write(struct.pack("<f", float(arrays.v_b3)))
        handle.write(np.ascontiguousarray(arrays.v_w4, dtype=np.float32).tobytes())
        handle.write(struct.pack("<f", float(arrays.v_b4)))


def read_model(path: str | Path) -> Arrays:
    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(f"bad magic in {path}: {raw[:8]!r}")
    (version, channels, codebook_size, groups, hidden1, hidden2, globals_dim, flags,
     feature_scale, policy_scale) = struct.unpack_from("<IIIIIIIIff", raw, 8)
    if version != VERSION:
        raise ValueError(f"unsupported version {version}")
    if codebook_size != CODEBOOK_SIZE or groups != 9:
        raise ValueError("codebook/group count mismatch")
    offset = HEADER_SIZE

    def take_int16(count: int) -> np.ndarray:
        nonlocal offset
        out = np.frombuffer(raw, dtype="<i2", count=count, offset=offset).copy()
        offset += 2 * count
        return out

    def take_float32(count: int) -> np.ndarray:
        nonlocal offset
        out = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).copy()
        offset += 4 * count
        return out

    def take_scalar() -> float:
        nonlocal offset
        value = struct.unpack_from("<f", raw, offset)[0]
        offset += 4
        return float(value)

    codebook = take_int16(codebook_size * channels).reshape(codebook_size, channels)
    cell_w = take_int16(channels)
    cell_b = take_scalar()
    num_w = take_int16(9 * channels).reshape(9, channels)
    num_b = take_float32(9)
    num_g = take_float32(9 * globals_dim).reshape(9, globals_dim)
    v_w1 = take_float32(hidden1 * (10 * channels + globals_dim)).reshape(hidden1, 10 * channels + globals_dim)
    v_b1 = take_float32(hidden1)
    v_w2 = take_float32(hidden2 * hidden1).reshape(hidden2, hidden1)
    v_b2 = take_float32(hidden2)
    v_w3 = take_float32(hidden2)
    v_b3 = take_scalar()
    v_w4 = take_float32(hidden2)
    v_b4 = take_scalar()
    return Arrays(codebook, cell_w, cell_b, num_w, num_b, num_g, v_w1, v_b1, v_w2, v_b2,
                  v_w3, v_b3, v_w4, v_b4)


def pooled_from_indices(indices: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """(N, 81) indices -> (N, 10C) pooled features, float32."""
    e = codebook[indices].astype(np.float32)  # N,81,C
    n, cells, c = e.shape
    mean = e.mean(axis=1) / FEATURE_SCALE
    groups = e.reshape(n, 3, 3, 3, 3, c).mean(axis=(2, 4)).reshape(n, 9, c) / FEATURE_SCALE
    return np.concatenate([mean, groups.reshape(n, 9 * c)], axis=1).astype(np.float32)


def numpy_forward(arrays: Arrays, indices: np.ndarray, globals_: np.ndarray) -> dict:
    """The C++ forward, in numpy.  Returns score (points), win, cell and number logits."""
    x = np.concatenate([pooled_from_indices(indices, arrays.codebook), globals_.astype(np.float32)], axis=1)
    h1 = np.maximum(x @ arrays.v_w1.T.astype(np.float32) + arrays.v_b1, 0.0)
    h2 = np.maximum(h1 @ arrays.v_w2.T.astype(np.float32) + arrays.v_b2, 0.0)
    score = h2 @ arrays.v_w3.astype(np.float32) + arrays.v_b3
    win_logit = h2 @ arrays.v_w4.astype(np.float32) + arrays.v_b4
    win = 1.0 / (1.0 + np.exp(-win_logit))

    rows = arrays.codebook[indices].astype(np.int32)      # N,81,C
    cell_int = rows @ arrays.cell_w.astype(np.int32)      # exact int32
    cell = cell_int.astype(np.float32) / (FEATURE_SCALE * POLICY_SCALE) + arrays.cell_b
    num_int = np.einsum("nk,bck->bcn", arrays.num_w.astype(np.int32), rows)
    num = num_int.astype(np.float32) / (FEATURE_SCALE * POLICY_SCALE)
    num = num + arrays.num_b.reshape(1, 1, 9)
    num = num + globals_.astype(np.float32) @ arrays.num_g.T
    return {"score": score, "win": win, "cell": cell, "num": num}


def arrays_from_torch(model) -> Arrays:
    """Pull a trained `ShuyiNnue` into the quantized arrays the file stores."""
    import torch  # local import: only training needs torch

    with torch.no_grad():
        codebook = quantize_codebook(model.codebook.weight.detach().cpu().numpy())
        cell_w = quantize_policy(model.cell_w.detach().cpu().numpy())
        num_w = quantize_policy(model.num_w.detach().cpu().numpy())
        return Arrays(
            codebook=codebook,
            cell_w=cell_w,
            cell_b=float(model.cell_b.detach().cpu()),
            num_w=num_w,
            num_b=model.num_b.detach().cpu().numpy().astype(np.float32),
            num_g=model.num_g.detach().cpu().numpy().astype(np.float32),
            v_w1=model.v1.weight.detach().cpu().numpy().astype(np.float32),
            v_b1=model.v1.bias.detach().cpu().numpy().astype(np.float32),
            v_w2=model.v2.weight.detach().cpu().numpy().astype(np.float32),
            v_b2=model.v2.bias.detach().cpu().numpy().astype(np.float32),
            v_w3=model.v3.weight.detach().cpu().numpy().reshape(-1).astype(np.float32),
            v_b3=float(model.v3.bias.detach().cpu()),
            v_w4=model.v4.weight.detach().cpu().numpy().reshape(-1).astype(np.float32),
            v_b4=float(model.v4.bias.detach().cpu()),
        )
