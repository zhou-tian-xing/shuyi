"""Read and write SHUYINUE model files (format v2) -- the mirror of src/net.cpp.

    header  64 bytes, little endian
    arrays  codebook int16, then the policy head's quantised vectors, its float
            tables, then the value head

Two numbers in here are load-bearing:

  * `FEATURE_SCALE = 32` -- the codebook's int16 unit.  Features are clamped to
    +-512 real, i.e. +-16384 as int16, so the int32 accumulators cannot overflow.
  * `POLICY_SCALE = 1024` -- the unit of cell/num/mod weights.  The quantised
    ranges (codebook 16384, policy 2048, modulation 4096) are chosen so that a
    32-wide int16 dot product stays below 2^31: the C++ side does that dot in
    int32 and the parity test would catch an overflow instead of wrapping quietly.

`numpy_forward` reproduces the C++ forward (int16 dots, float32 head) so
`tests/test_parity.py` can compare the two without torch.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .patterns import CELLS, CELL_GROUP, CODEBOOK_SIZE

MAGIC = b"SHUYINUE"
VERSION = 2
VERSION_CELL_ID = 3  # v3 appends the per-cell identity query
VERSION_SPATIAL = 4  # v4 appends rows, columns and the number ledger
VERSION_TRUNK = 5  # v5 reads the spatial trunk output (float policy weights)
VERSION_TRUNK_NO_HANDS = 6  # v6: the value path drops the 18 hand globals
VERSION_TRUNK_VALUE = 7  # v7: value-only film switch and/or content-weighted value pools
HAND_GLOBALS = 18
CONTEST = 18
VALUE_INPUT_SPATIAL = 28 * 32 + 18 + 24  # 938: pooled blocks + ledger + globals
VALUE_INPUT_TRUNK = 11 * 32 + 24  # 376: mean + 9 region means + max + globals
# v5 stores the codebook at a finer unit than the int16 policy dot of v2 needed:
# the spatial trunk is float, so the only quantisation left is the codebook
# itself, and 1/32 was visibly coarser than the trained features.
V5_FEATURE_SCALE = 256.0
HEADER_SIZE = 64
FEATURE_SCALE = 32.0
POLICY_SCALE = 1024.0
CONTEXT = 8  # default modulation width; the file carries the real one in flags

CODEBOOK_CLAMP = 16384
POLICY_CLAMP = 2048
MOD_CLAMP = 4096


@dataclass
class Arrays:
    codebook: np.ndarray      # (CODEBOOK_SIZE, C) int16
    cell_w: np.ndarray        # (C,) int16
    cell_b: float
    cell_pos: np.ndarray      # (81,) float32
    num_w: np.ndarray         # (9, C) int16
    num_b: np.ndarray         # (9,) float32
    num_pos: np.ndarray       # (81, 9) float32
    region_w: np.ndarray      # (C,) float32
    mod_w: np.ndarray         # (8, C) int16
    mod_h_w: np.ndarray       # (8, 10C+K) float32
    mod_h_b: np.ndarray       # (8,) float32
    num_ctx: np.ndarray       # (9, 10C+K) float32
    v_w1: np.ndarray          # (H1, 10C+K) float32
    v_b1: np.ndarray
    v_w2: np.ndarray          # (H2, H1)
    v_b2: np.ndarray
    v_w3: np.ndarray          # (H2,)
    v_b3: float
    v_w4: np.ndarray          # (H2,)
    v_b4: float
    # v3 only: cell(c) += <cell_id[c], cell_key * ctx> / POLICY_SCALE
    cell_id: np.ndarray | None = None    # (81, W) int16
    cell_key: np.ndarray | None = None   # (W, valueInput) float32

    @property
    def spatial(self) -> bool:
        return self.v_w1.shape[1] == VALUE_INPUT_SPATIAL

    @property
    def channels(self) -> int:
        return self.codebook.shape[1]


def quantize_codebook(weights: np.ndarray, scale: float = FEATURE_SCALE) -> np.ndarray:
    return np.clip(np.rint(weights.astype(np.float64) * scale),
                   -CODEBOOK_CLAMP, CODEBOOK_CLAMP).astype(np.int16)


def quantize_policy(weights: np.ndarray, clamp: int = POLICY_CLAMP) -> np.ndarray:
    return np.clip(np.rint(weights.astype(np.float64) * POLICY_SCALE), -clamp, clamp).astype(np.int16)


def write_model(path: str | Path, arrays: Arrays) -> None:
    channels = arrays.codebook.shape[1]
    hidden1 = arrays.v_w1.shape[0]
    hidden2 = arrays.v_w2.shape[0]
    value_input = arrays.v_w1.shape[1]
    spatial = arrays.spatial
    if spatial:
        globals_dim = value_input - 28 * channels - CONTEST
    else:
        globals_dim = value_input - 10 * channels
    assert arrays.codebook.shape[0] == CODEBOOK_SIZE, "codebook size mismatch"
    assert arrays.num_ctx.shape[1] == value_input, "value head input width mismatch"
    context = int(arrays.mod_w.shape[0])
    assert arrays.mod_w.shape == (context, channels), "modulation shape mismatch"
    assert arrays.mod_h_w.shape == (context, value_input), "modulation input mismatch"
    assert 1 <= context <= 64, "context width out of range"
    cell_id_dim = 0 if arrays.cell_id is None else int(arrays.cell_id.shape[1])
    if cell_id_dim:
        assert arrays.cell_id.shape == (CELLS, cell_id_dim), "cell-id shape mismatch"
        assert arrays.cell_key.shape == (cell_id_dim, value_input), "cell-key shape mismatch"
        assert 1 <= cell_id_dim <= 128, "cell-id width out of range"
    if spatial:
        version = VERSION_SPATIAL
    elif cell_id_dim:
        version = VERSION_CELL_ID
    else:
        version = VERSION
    flags = 1 | (context << 8) | (cell_id_dim << 16)
    header = struct.pack(
        "<8sIIIIIIIIffIIQ",
        MAGIC, version, channels, CODEBOOK_SIZE, 9, hidden1, hidden2, globals_dim,
        flags, FEATURE_SCALE, FEATURE_SCALE * POLICY_SCALE, value_input, 0, 0,
    )
    assert len(header) == HEADER_SIZE
    with open(path, "wb") as handle:
        handle.write(header)

        def put_i16(a):
            handle.write(np.ascontiguousarray(a, dtype=np.int16).tobytes())

        def put_f32(a):
            handle.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

        def put_scalar(v):
            handle.write(struct.pack("<f", float(v)))

        put_i16(arrays.codebook)
        put_i16(arrays.cell_w)
        put_scalar(arrays.cell_b)
        put_f32(arrays.cell_pos)
        put_i16(arrays.num_w)
        put_f32(arrays.num_b)
        put_f32(arrays.num_pos)
        put_f32(arrays.region_w)
        put_i16(arrays.mod_w)
        put_f32(arrays.mod_h_w)
        put_f32(arrays.mod_h_b)
        put_f32(arrays.num_ctx)
        put_f32(arrays.v_w1)
        put_f32(arrays.v_b1)
        put_f32(arrays.v_w2)
        put_f32(arrays.v_b2)
        put_f32(arrays.v_w3)
        put_scalar(arrays.v_b3)
        put_f32(arrays.v_w4)
        put_scalar(arrays.v_b4)
        if cell_id_dim:
            put_i16(arrays.cell_id)
            put_f32(arrays.cell_key)


def write_trunk_model(path: str | Path, model) -> None:
    """Write the v5/v6 file for a `ShuyiNnue` trained with a spatial trunk.

    v5 is a clean break from the quantised v2 layout: the spatial features are
    float, so the policy weights are stored as float too and the codebook alone
    keeps its int16 unit.  The header carries the trunk depth and where the
    global film acts; the engine refuses a pre-trunk film because that would
    change all 81 cells on every move and give up the incremental update.

    v6 is v5 with the value path detached from the hand counts: the value head
    reads 358 inputs (no hands), and the value feature map applies the same film
    weights to the globals with the 18 hand columns zeroed.  The policy film,
    modulation and number prior still read all 376.  The header's reserved word
    stores the policy input width so the engine knows both widths.
    """
    import torch

    if not getattr(model, "trunk_blocks", 0):
        raise ValueError("write_trunk_model needs a model trained with --trunk-blocks > 0")
    channels = int(model.channels)
    hidden1 = int(model.hidden1)
    hidden2 = int(model.hidden2)
    value_input = int(model.value_inputs)
    policy_input = int(getattr(model, "policy_inputs", value_input))
    no_hands = bool(getattr(model, "value_no_hands", False))
    value_film = getattr(model, "value_film", "shared")
    value_pool = int(getattr(model, "value_pool", 0))
    value_layout = value_film == "none" or value_pool > 0
    assert policy_input == 11 * channels + int(model.globals_dim), policy_input
    assert value_input == (policy_input - (HAND_GLOBALS if no_hands else 0)
                           + channels * value_pool), value_input
    assert channels == 32, "the engine's pattern width is fixed at 32"
    context = int(model.context)
    film = {"none": 0, "pre": 1, "post": 2}[model.trunk_film]
    if film == 1:
        raise ValueError("v5/v6 cannot express a pre-trunk film; use --trunk-film post")
    if value_layout:
        if no_hands:
            raise ValueError("legacy value_no_hands cannot be combined with v7 value options")
        if film != 2:
            raise ValueError("v7 value options need the policy's post-trunk film")
        if value_film not in ("shared", "none"):
            raise ValueError("value_film must be 'shared' or 'none'")
    if film:
        assert model.film.in_features == policy_input, model.film.in_features
    with torch.no_grad():
        codebook = (model.codebook.weight if hasattr(model.codebook, "weight")
                    else model.codebook.table())
        codebook = quantize_codebook(codebook.detach().cpu().numpy(), V5_FEATURE_SCALE)
        flags = 1 | (context << 8)
        if value_layout:
            version = VERSION_TRUNK_VALUE
            film_field = film | ((2 if value_film == "shared" else 0) << 8) | (value_pool << 16)
        else:
            version = VERSION_TRUNK_NO_HANDS if no_hands else VERSION_TRUNK
            film_field = film
        header = struct.pack(
            "<8sIIIIIIIIffIIII",
            MAGIC, version, channels, CODEBOOK_SIZE, 9, hidden1, hidden2,
            int(model.globals_dim), flags, V5_FEATURE_SCALE, V5_FEATURE_SCALE * POLICY_SCALE,
            value_input, int(model.trunk_blocks), film_field,
            policy_input if (no_hands or value_layout) else 0,
        )
        assert len(header) == HEADER_SIZE
        with open(path, "wb") as handle:
            handle.write(header)

            def put_f(a):
                handle.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

            def put_scalar(v):
                handle.write(struct.pack("<f", float(v)))

            handle.write(np.ascontiguousarray(codebook, dtype=np.int16).tobytes())
            put_f(model.cell_w.detach().cpu().numpy())
            put_scalar(model.cell_b.detach().cpu())
            put_f(model.cell_pos.detach().cpu().numpy())
            put_f(model.num_w.detach().cpu().numpy())
            put_f(model.num_b.detach().cpu().numpy())
            put_f(model.num_pos.detach().cpu().numpy())
            put_f(model.reg_w.detach().cpu().numpy())
            put_f(model.mod_w.detach().cpu().numpy())          # [context][C]
            put_f(model.mod_h.weight.detach().cpu().numpy())   # [context][policyInput]
            put_f(model.mod_h.bias.detach().cpu().numpy())
            put_f(model.num_ctx.detach().cpu().numpy())        # [9][policyInput]
            put_f(model.v1.weight.detach().cpu().numpy())      # [h1][valueInput]
            put_f(model.v1.bias.detach().cpu().numpy())
            put_f(model.v2.weight.detach().cpu().numpy())      # [h2][h1]
            put_f(model.v2.bias.detach().cpu().numpy())
            put_f(model.v3.weight.detach().cpu().numpy())
            put_scalar(model.v3.bias.detach().cpu())
            put_f(model.v4.weight.detach().cpu().numpy())
            put_scalar(model.v4.bias.detach().cpu())
            if film:
                put_f(model.film.weight.detach().cpu().numpy())  # [2C][policyInput]
                put_f(model.film.bias.detach().cpu().numpy())
            # The engine reads one block of each tensor across all blocks:
            # [dw of every block][dw bias][pointwise of every block][pw bias].
            for block in model.trunk:
                # depthwise: [channel][3][3] -> [offset][channel] (row-major offsets)
                dw = block.depthwise.weight.detach().cpu().numpy()[:, 0, :, :]
                put_f(np.ascontiguousarray(dw.reshape(channels, 9).T))
            for block in model.trunk:
                put_f(block.depthwise.bias.detach().cpu().numpy())
            for block in model.trunk:
                put_f(block.pointwise.weight.detach().cpu().numpy()[:, :, 0, 0])
            for block in model.trunk:
                put_f(block.pointwise.bias.detach().cpu().numpy())
            if value_layout and value_pool:
                # Appended only in v7: one 32-wide query per value pool.
                put_f(model.value_pool_q.detach().cpu().numpy())  # [pool][channels]


def read_model(path: str | Path) -> Arrays:
    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(f"bad magic in {path}: {raw[:8]!r}")
    (version, channels, codebook_size, groups, hidden1, hidden2, globals_dim, flags,
     feature_scale, policy_scale) = struct.unpack_from("<IIIIIIIIff", raw, 8)
    header_value_input = struct.unpack_from("<I", raw, 48)[0]
    if version not in (VERSION, VERSION_CELL_ID, VERSION_SPATIAL):
        raise ValueError(f"unsupported version {version} (this build reads v2, v3 and v4)")
    if codebook_size != CODEBOOK_SIZE or groups != 9:
        raise ValueError("codebook/group count mismatch")
    context = (flags >> 8) & 0xFF
    if not 1 <= context <= 64:
        raise ValueError(f"unsupported context width {context}")
    spatial = version == VERSION_SPATIAL
    if spatial:
        value_input = 28 * channels + CONTEST + globals_dim
        if header_value_input not in (0, value_input):
            raise ValueError("value-head input width does not match the version")
    else:
        value_input = 10 * channels + globals_dim
        if header_value_input not in (0, value_input):
            raise ValueError("unexpected value-head input width")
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
    cell_pos = take_float32(CELLS)
    num_w = take_int16(9 * channels).reshape(9, channels)
    num_b = take_float32(9)
    num_pos = take_float32(CELLS * 9).reshape(CELLS, 9)
    region_w = take_float32(channels)
    mod_w = take_int16(context * channels).reshape(context, channels)
    mod_h_w = take_float32(context * value_input).reshape(context, value_input)
    mod_h_b = take_float32(context)
    num_ctx = take_float32(9 * value_input).reshape(9, value_input)
    v_w1 = take_float32(hidden1 * value_input).reshape(hidden1, value_input)
    v_b1 = take_float32(hidden1)
    v_w2 = take_float32(hidden2 * hidden1).reshape(hidden2, hidden1)
    v_b2 = take_float32(hidden2)
    v_w3 = take_float32(hidden2)
    v_b3 = take_scalar()
    v_w4 = take_float32(hidden2)
    v_b4 = take_scalar()
    cell_id_dim = (flags >> 16) & 0xFF
    cell_id = cell_key = None
    if cell_id_dim:
        cell_id = take_int16(CELLS * cell_id_dim).reshape(CELLS, cell_id_dim)
        cell_key = take_float32(cell_id_dim * value_input).reshape(cell_id_dim, value_input)
    return Arrays(codebook, cell_w, cell_b, cell_pos, num_w, num_b, num_pos, region_w,
                  mod_w, mod_h_w, mod_h_b, num_ctx, v_w1, v_b1, v_w2, v_b2, v_w3, v_b3,
                  v_w4, v_b4, cell_id, cell_key)


def pooled_from_indices(indices: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 81) -> (mean over the board, region means), both divided by the feature scale."""
    e = codebook[indices].astype(np.float32)
    n, _cells, c = e.shape
    mean = e.mean(axis=1) / FEATURE_SCALE
    regions = e.reshape(n, 3, 3, 3, 3, c).mean(axis=(2, 4)).reshape(n, 9, c) / FEATURE_SCALE
    return mean, regions


def row_col_from_indices(indices: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 81) -> (row means, column means), divided by the feature scale."""
    e = codebook[indices].astype(np.float32)
    n, _cells, c = e.shape
    grid = e.reshape(n, 9, 9, c)
    rows = grid.mean(axis=2) / FEATURE_SCALE
    cols = grid.mean(axis=1) / FEATURE_SCALE
    return rows, cols


def _cross_max(field: np.ndarray) -> np.ndarray:
    """Max over the cross (self + four orthogonal neighbours) of an (N, 9, 9) field."""
    out = field.copy()
    out[:, 1:, :] = np.maximum(out[:, 1:, :], field[:, :-1, :])
    out[:, :-1, :] = np.maximum(out[:, :-1, :], field[:, 1:, :])
    out[:, :, 1:] = np.maximum(out[:, :, 1:], field[:, :, :-1])
    out[:, :, :-1] = np.maximum(out[:, :, :-1], field[:, :, 1:])
    return out


def contest_from_boards(boards: np.ndarray) -> np.ndarray:
    """The number ledger: (N, 18) how many empty cells each number can still take.

    For side s and number n the count is the number of empty cells whose enemy
    cross maximum is below n (so placing n there is legal by the blocking rule
    and wins the cell), and zero when the side has no copy of n left.
    """
    b = boards.reshape(len(boards), 9, 9).astype(np.int16)
    red = np.where(b > 0, b, 0)
    blk = np.where(b < 0, -b, 0).astype(np.int16)
    red_max = _cross_max(red).reshape(len(b), CELLS)
    black_max = _cross_max(blk).reshape(len(b), CELLS)
    empty = (b == 0).reshape(len(b), CELLS)
    out = np.zeros((len(b), CONTEST), dtype=np.float32)
    for side, enemy_max in ((0, black_max), (1, red_max)):
        for number in range(1, 10):
            reach = np.zeros(len(b), dtype=np.int32)
            for m in range(number):
                reach += ((enemy_max == m) & empty).sum(axis=1)
            placed = (b == (number if side == 0 else -number)).sum(axis=(1, 2))
            out[:, side * 9 + number - 1] = np.where(placed >= 3, 0.0, reach / 81.0)
    return out


def build_ctx(indices: np.ndarray, globals_: np.ndarray, codebook: np.ndarray,
              contest: np.ndarray | None = None) -> np.ndarray:
    """The value head's input: pooled blocks, then the spatial blocks when present."""
    mean, regions = pooled_from_indices(indices, codebook)
    n = indices.shape[0]
    parts = [mean, regions.reshape(n, 9 * codebook.shape[1])]
    if contest is not None:
        rows, cols = row_col_from_indices(indices, codebook)
        parts += [rows.reshape(n, 9 * codebook.shape[1]), cols.reshape(n, 9 * codebook.shape[1]),
                  contest.astype(np.float32)]
    parts.append(globals_.astype(np.float32))
    return np.concatenate(parts, axis=1)


def numpy_forward(arrays: Arrays, indices: np.ndarray, globals_: np.ndarray,
                  contest: np.ndarray | None = None) -> dict:
    """The C++ forward, in numpy.  Returns score, win, cell and number logits."""
    if arrays.spatial and contest is None:
        raise ValueError("a v4 model needs `contest` (see contest_from_boards)")
    ctx = build_ctx(indices, globals_, arrays.codebook, contest)
    _, regions = pooled_from_indices(indices, arrays.codebook)

    h1 = np.maximum(ctx @ arrays.v_w1.T.astype(np.float32) + arrays.v_b1, 0.0)
    h2 = np.maximum(h1 @ arrays.v_w2.T.astype(np.float32) + arrays.v_b2, 0.0)
    score = h2 @ arrays.v_w3.astype(np.float32) + arrays.v_b3
    win = 1.0 / (1.0 + np.exp(-(h2 @ arrays.v_w4.astype(np.float32) + arrays.v_b4)))

    unit = 1.0 / (FEATURE_SCALE * POLICY_SCALE)
    hctx = np.tanh(ctx @ arrays.mod_h_w.T.astype(np.float32) + arrays.mod_h_b)
    w_node = arrays.cell_w.astype(np.int64)[None, :] + np.rint(
        hctx @ arrays.mod_w.astype(np.float32))
    w_node = np.clip(w_node, -32768, 32767).astype(np.int64)

    rows = arrays.codebook[indices].astype(np.int64)  # N, 81, C
    local = np.einsum("nck,nk->nc", rows, w_node).astype(np.float32) * unit
    region_score = regions @ arrays.region_w.astype(np.float32)  # N, 9
    cell = local + arrays.cell_b + arrays.cell_pos[None, :] + region_score[:, CELL_GROUP]
    if arrays.cell_id is not None and arrays.cell_id.size:
        key = ctx @ arrays.cell_key.astype(np.float32).T          # N, W
        cell = cell + (key @ arrays.cell_id.astype(np.float32).T) / POLICY_SCALE

    num_int = np.einsum("nck,ok->nco", rows, arrays.num_w.astype(np.int64)).astype(np.float32)
    num = num_int * unit + arrays.num_b.reshape(1, 1, 9) + arrays.num_pos.reshape(1, CELLS, 9)
    num = num + (ctx @ arrays.num_ctx.T.astype(np.float32))[:, None, :]
    num = num + cell[:, :, None]
    return {"score": score, "win": win, "cell": cell, "num": num}


def arrays_from_torch(model) -> Arrays:
    """Pull a trained `ShuyiNnue` into the quantized arrays the file stores."""
    import torch  # local import: only training needs torch

    with torch.no_grad():
        def f32(t):
            return t.detach().cpu().numpy().astype(np.float32)

        # A `CrossMapping` codebook has no `weight`; materialise its 177,100-row
        # table, which is the only thing the file format stores.
        codebook = (model.codebook.weight if hasattr(model.codebook, "weight")
                    else model.codebook.table())
        return Arrays(
            codebook=quantize_codebook(codebook.detach().cpu().numpy()),
            cell_w=quantize_policy(model.cell_w.detach().cpu().numpy()),
            cell_b=float(model.cell_b.detach().cpu()),
            cell_pos=f32(model.cell_pos).reshape(-1),
            num_w=quantize_policy(model.num_w.detach().cpu().numpy()),
            num_b=f32(model.num_b).reshape(-1),
            num_pos=f32(model.num_pos).reshape(CELLS, 9),
            region_w=f32(model.reg_w).reshape(-1),
            mod_w=quantize_policy(model.mod_w.detach().cpu().numpy(), MOD_CLAMP),
            mod_h_w=f32(model.mod_h.weight),
            mod_h_b=f32(model.mod_h.bias),
            num_ctx=f32(model.num_ctx),
            v_w1=f32(model.v1.weight),
            v_b1=f32(model.v1.bias),
            v_w2=f32(model.v2.weight),
            v_b2=f32(model.v2.bias),
            v_w3=f32(model.v3.weight).reshape(-1),
            v_b3=float(model.v3.bias.detach().cpu()),
            v_w4=f32(model.v4.weight).reshape(-1),
            v_b4=float(model.v4.bias.detach().cpu()),
            cell_id=(quantize_policy(model.cell_id.detach().cpu().numpy())
                     if getattr(model, "cell_id_dim", 0) else None),
            cell_key=(f32(model.cell_key.weight)
                      if getattr(model, "cell_id_dim", 0) else None),
        )
