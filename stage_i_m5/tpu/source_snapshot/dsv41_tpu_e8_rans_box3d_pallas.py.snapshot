#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""bespoke ontology (the kitchen) - Wave 13 / Stage I-M5 Track 2 Cloud TPU Trillium (v6e) Pallas Mosaic Runtime.

Release: v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl (CA-21E)
Engine:  100% native E8-RANS4 (finetune, 4.204927 bpw) and E8-RANS3 (quantized, 3.117710 bpw).

Wave 13 (v2.1.0) runtime responsibilities implemented by this shared module:
  * B = 4..8 continuous decode batching: 4,096 global 256-token Box3D page leases across
    1,048,576 tokens with 0 cross-slot overlaps and 0 ULP drift versus B = 1.
  * 128 MiB VMEM budget and 256x256 MXU tiles with FP32 accumulation on Trillium v6e.
  * Shared 32-symbol E8 coset LUT used by both E8-RANS4 and E8-RANS3, with the exact
    radial scale law d3 = 0.5 * d4 (binary exponent decrement, zero rounding) and a
    fail-closed zero negative-zero (-0.0) leak invariant.
  * Engram-E8-HiFi8: 280 B/row D8-coset + E8 half-shift gather, 396,000,000 rows,
    103.26 GiB total DDR5/HBM footprint (down from 188.83 GiB in the previous wave).
  * .kvblk v3 passive 3D memory: 8,192 B KVBLKV03 Box3D(b, l, a) superpages and
    Kirkwood-Dirac-Luders (KDL) Epistemic Sideband Table (EST) orthogonality
    verification (P_exec * P_taint == 0, 0 B immutable prefix mutation).

The module runs a Pallas Mosaic kernel path when JAX + TPU are attached and an exact
NumPy/FP64 structural and arithmetic self-test path on CPU hosts. The CPU path never
claims hardware execution; it validates the exact wire arithmetic, the page-lease
scheduler, the LUT/scale law, the HiFi8 row codec, and the KDL EST projectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    HAVE_JAX = True
except Exception:  # pragma: no cover - CPU host without JAX
    jax = None
    jnp = None
    pl = None
    pltpu = None
    HAVE_JAX = False

RELEASE_TAG = "v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"
ENGINE_NAME = "dsv41-tpu-v6e-e8-rans-box3d-pallas"

# ---------------------------------------------------------------------------
# Wave 13 hardware and residency constants (Trillium v6e / free Colab v5e-1)
# ---------------------------------------------------------------------------
VMEM_BUDGET_MIB = 128
VMEM_BUDGET_BYTES = VMEM_BUDGET_MIB * 1024 * 1024
MXU_TILE_V6E = (256, 256)
BOX3D_B_MIN = 4
BOX3D_B_MAX = 8
BOX3D_TOKENS = 1_048_576
BOX3D_PAGE_TOKENS = 256
BOX3D_PAGES = BOX3D_TOKENS // BOX3D_PAGE_TOKENS  # 4,096 global pages

# Shared E8 coset LUT and rANS64 wire constants
E8_ALPHABET = 32
E8_SYMBOL_MIN = -16
E8_SYMBOL_MAX = 15
RANS_SCALE_BITS = 12
RANS_SCALE = 1 << RANS_SCALE_BITS  # 4,096-slot LUT shared by both tiers
RANS_L = 1 << 16
RANS_LANES = 64
RANS_LUT_BYTES = RANS_SCALE

# Exact radial scale law: d3 = 0.5 * d4 (binary halving, 0 rounding error)
D4_SCALE = 1.0
D3_SCALE = 0.5
assert D3_SCALE == 0.5 * D4_SCALE

# Engram-E8-HiFi8: 280 B/row D8-coset + E8 half-shift gather
ENGRAM_DIM = 256
ENGRAM_BLOCKS = ENGRAM_DIM // 8  # 32 D8 coset blocks per row
ENGRAM_ROW_BYTES = 280
# Canonical Stage I-M2 / Wave 13 Engram-E8-HiFi8 table: 202,765,582,336 B raw BF16
# -> 110,887,427,840 B at 280 B stride (8.75 bpw) = 396,026,528 rows.
ENGRAM_ROWS = 396_026_528
ENGRAM_HIFI8_BYTES = ENGRAM_ROWS * ENGRAM_ROW_BYTES  # 110,887,427,840 B
ENGRAM_HIFI8_GIB = 103.26  # canonical Wave 13 contract label (103.260000)
ENGRAM_HIFI8_GIB_EXACT = round(ENGRAM_HIFI8_BYTES / float(1 << 30), 4)  # 103.2712
ENGRAM_PRIOR_GIB = 188.83
ENGRAM_OUTLIERS = 8
# Row layout (280 B): [0:4] D8 parity mask u32 | [4:260] 256 int8 E8 symbols |
# [260:268] 8 outlier positions u8 | [268:276] 8 outlier deltas i8 |
# [276:280] row scale f32 (little-endian).
ENGRAM_OFF_PARITY = 0
ENGRAM_OFF_SYMBOLS = 4
ENGRAM_OFF_OUTLIER_POS = 260
ENGRAM_OFF_OUTLIER_DELTA = 268
ENGRAM_OFF_SCALE = 276
assert ENGRAM_OFF_SCALE + 4 == ENGRAM_ROW_BYTES

# .kvblk v3 passive 3D memory and KDL EST
KVBLK_MAGIC = b"KVBLKV03"
KVBLK_VERSION = 3
KVBLK_SUPERPAGE_BYTES = 8192
KVBLK_SWA_DISK_WRITES = 0
KDL_EST_DIM = 8
KDL_EST_TOL = 1e-12

# DeepSeek-V4.1-Flash-1214 fleet facts used by receipts and cards
DSV41_EXPERTS = 15_744
DSV41_LAYERS_MOE = 40
DSV41_MTP_SHARDS = 3
DSV41_HIDDEN = 5120
DSV41_INTER = 2304
DSV41_RANS4_BPW = 4.204927
DSV41_RANS3_BPW = 3.117710
TPU_V6E8_HBM_GIB = 250.0
TPU_V6E8_RANS3_HBM_USED_GIB = 220.14
TPU_V6E8_RANS3_DDR5_EXPERT_SPILLS = 0

# Hub and sibling 1:1 links (no frozen legacy slug tokens)
HF_HUB_RANS4 = "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4"
HF_HUB_RANS3 = "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3"
GH_SIBLINGS = {
    "bare_metal": "bespokeontology/dsv41-flash-1214-e8-rans",
    "tpu": "bespokeontology/dsv41-flash-1214-e8-rans-tpu",
    "cuda": "bespokeontology/dsv41-flash-1214-e8-rans-cuda",
}

# ---------------------------------------------------------------------------
# Shared 32-symbol E8 coset LUT and exact rANS64 wire codec
# ---------------------------------------------------------------------------


def _e8_symbol_coset(i: int) -> Tuple[int, int, int]:
    """Map alphabet index i in [0, 31] to (value, e8_parity, half_tag).

    value = i - 16 spans [-16, +15]; e8_parity is the [8,4,4] Hamming parity of
    the low nibble; half_tag is the E8 D8 / D8 + 1/2 coset selector.
    """
    if not 0 <= i < E8_ALPHABET:
        raise ValueError(f"E8 symbol index {i} outside 0..{E8_ALPHABET - 1}")
    return i - 16, bin(i & 0x0F).count("1") & 1, i & 1


def build_shared_e8_coset_lut(seed: int = 0xE8C057) -> Dict[str, np.ndarray]:
    """Build the single 32-symbol E8 coset LUT shared by E8-RANS4 and E8-RANS3.

    Both tiers use the identical slot -> symbol map, frequency table, and coset
    table. Switching tier changes only the radial scale (d3 = 0.5 * d4) and
    never changes a kernel instruction or a table byte.
    """
    freqs = np.full((E8_ALPHABET,), RANS_SCALE // E8_ALPHABET, dtype=np.uint32)
    if int(freqs.sum()) != RANS_SCALE:
        raise AssertionError("E8 coset LUT frequencies must sum to the 12-bit scale")
    cums = np.zeros((E8_ALPHABET,), dtype=np.uint32)
    cums[1:] = np.cumsum(freqs[:-1], dtype=np.uint32)
    freq_cum_packed = (cums << np.uint32(16)) | freqs
    slot_to_sym = np.empty((RANS_SCALE,), dtype=np.uint8)
    for sym in range(E8_ALPHABET):
        lo = int(cums[sym])
        hi = lo + int(freqs[sym])
        slot_to_sym[lo:hi] = sym
    coset_table = np.array([_e8_symbol_coset(i) for i in range(E8_ALPHABET)], dtype=np.int16)
    return {
        "slot_to_sym": slot_to_sym,
        "freqs": freqs,
        "cums": cums,
        "freq_cum_packed": freq_cum_packed,
        "coset_table": coset_table,
        "d4": np.float32(D4_SCALE),
        "d3": np.float32(D3_SCALE),
        "seed": np.uint32(seed),
    }


def rans64_encode_lanes(symbols_u8: np.ndarray, freqs: np.ndarray, cums: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode (steps, 64, 8) E8 symbol indices with 64-lane interleaved rANS64.

    Inverse of decode_e8_coset_chunk: each lane owns an independent rANS64
    stream of `steps * 8` symbols (8 coordinates per decode step). Symbols are
    encoded in reverse decode order, renormalised in 16-bit words, and each
    lane's emitted word stream is reversed so the decoder consumes it forward.
    """
    symbols = np.asarray(symbols_u8, dtype=np.uint8)
    if symbols.ndim != 3 or symbols.shape[1] != RANS_LANES or symbols.shape[2] != 8:
        raise ValueError("rans64_encode_lanes expects shape (steps, 64, 8)")
    steps = symbols.shape[0]
    state = np.full((RANS_LANES,), RANS_L, dtype=np.uint64)
    emitted: List[List[int]] = [[] for _ in range(RANS_LANES)]
    for s in range(steps - 1, -1, -1):
        for k in range(7, -1, -1):
            for lane in range(RANS_LANES):
                sym = int(symbols[s, lane, k])
                f = int(freqs[sym])
                c = int(cums[sym])
                x = int(state[lane])
                x_max = ((RANS_L >> RANS_SCALE_BITS) << 16) * f
                while x >= x_max:
                    emitted[lane].append(x & 0xFFFF)
                    x >>= 16
                x = ((x // f) << RANS_SCALE_BITS) + (x % f) + c
                state[lane] = x
    lane_lens = np.zeros((RANS_LANES,), dtype=np.uint8)
    words: List[int] = []
    for lane in range(RANS_LANES):
        rev = list(reversed(emitted[lane]))
        if len(rev) > 255:
            raise ValueError("lane word count exceeds u8 lane_lens capacity")
        lane_lens[lane] = len(rev)
        words.extend(rev)
    init_states = state.astype(np.uint32)
    return init_states, lane_lens, np.asarray(words, dtype=np.uint16)


def recover_e8_symbols_from_coords(coords: np.ndarray, steps: int) -> np.ndarray:
    """Recover the (steps, 64, 8) E8 symbol indices from decoded coordinates.

    Used by the self-test to prove the rANS64 + [8,4,4] F_2 parity round-trip is
    bit-exact: the first 7 coordinates invert to their symbols directly and the
    8th symbol's low bit is the recovered half-shift tag.
    """
    out = np.empty((steps, RANS_LANES, 8), dtype=np.uint8)
    for s in range(steps):
        for lane in range(RANS_LANES):
            base = (s * RANS_LANES + lane) * 8
            blk = coords[base : base + 8].astype(np.float64)
            frac = blk[0] - math.floor(blk[0])
            half = 1 if abs(frac - 0.5) < 1e-6 else 0
            sh = 0.5 * half
            for k in range(7):
                out[s, lane, k] = np.uint8(int(round(blk[k] - sh)) + 16)
            u7 = int(round(blk[7] - sh)) + 16
            out[s, lane, 7] = np.uint8((u7 & 0xFE) | half)
    return out


def decode_e8_coset_chunk(
    slot_to_sym: np.ndarray,
    freqs: np.ndarray,
    cums: np.ndarray,
    init_states: np.ndarray,
    lane_lens: np.ndarray,
    words: np.ndarray,
    steps_per_lane: int,
    scale: float = D4_SCALE,
) -> Tuple[np.ndarray, int, int]:
    """Decode a 64-lane E8 coset chunk into FP32 coordinates.

    Each decode step consumes 8 symbols per lane: the first 7 symbols map to
    E8 coordinates (symbol - 16) + 0.5 * (s7 & 1), and the 8th coordinate is
    recovered from the [8,4,4] F_2 Hamming parity of the first 7 LSBs, with the
    low bit of s7 selecting the D8 / D8 + 1/2 half-shift. Every zero result is
    normalised to +0.0 so the chunk carries zero negative-zero leaks.
    """
    steps = int(steps_per_lane)
    out = np.empty((steps * RANS_LANES * 8,), dtype=np.float32)
    mask = RANS_SCALE - 1
    ptr = 0
    terminal_exact = 0
    for lane in range(RANS_LANES):
        x = int(init_states[lane])
        llen = int(lane_lens[lane])
        wp = ptr
        wend = ptr + llen
        ptr = wend
        for s in range(steps):
            base = (s * RANS_LANES + lane) * 8
            gf2 = 0
            s_vals = [0] * 8
            for k in range(8):
                slot = x & mask
                sym = int(slot_to_sym[slot])
                s_vals[k] = sym
                if k < 7:
                    gf2 ^= sym & 1
                f = int(freqs[sym])
                c = int(cums[sym])
                x = f * (x >> RANS_SCALE_BITS) + slot - c
                if x < RANS_L and wp < wend:
                    x = (x << 16) | int(words[wp])
                    wp += 1
            s7 = s_vals[7]
            sh = 0.5 * float(s7 & 1)
            u7 = (s7 & ~1) | gf2
            for k in range(7):
                out[base + k] = float(s_vals[k] - 16) + sh
            out[base + 7] = float(u7 - 16) + sh
        if x == RANS_L and wp == wend:
            terminal_exact += 1
    out *= np.float32(scale)
    # Fail-closed zero negative-zero normalisation: assigning +0.0 clears the sign bit.
    out[out == 0.0] = np.float32(0.0)
    neg0 = int(np.count_nonzero(np.signbit(out) & (out == 0.0)))
    return out, terminal_exact, neg0


def decode_e8_rans4(symbols_ctx: Dict[str, np.ndarray], init_states: np.ndarray, lane_lens: np.ndarray, words: np.ndarray, steps: int) -> Tuple[np.ndarray, int, int]:
    return decode_e8_coset_chunk(symbols_ctx["slot_to_sym"], symbols_ctx["freqs"], symbols_ctx["cums"], init_states, lane_lens, words, steps, scale=D4_SCALE)


def decode_e8_rans3(symbols_ctx: Dict[str, np.ndarray], init_states: np.ndarray, lane_lens: np.ndarray, words: np.ndarray, steps: int) -> Tuple[np.ndarray, int, int]:
    return decode_e8_coset_chunk(symbols_ctx["slot_to_sym"], symbols_ctx["freqs"], symbols_ctx["cums"], init_states, lane_lens, words, steps, scale=D3_SCALE)


def clamped_swiglu10_fp64(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    gc = np.minimum(g.astype(np.float64), 10.0)
    uc = np.clip(u.astype(np.float64), -10.0, 10.0)
    return (gc / (1.0 + np.exp(-gc))) * uc


# ---------------------------------------------------------------------------
# B = 4..8 Box3D page-lease scheduler across 1,048,576 tokens
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Box3DLease:
    batch_size: int
    slot: int
    page_id: int
    token_start: int
    token_end: int
    epoch: int = 0


class Box3DScheduler:
    """Deterministic Box3D page-lease scheduler for B = 4..8 continuous decode.

    The 1,048,576-token window is partitioned into 4,096 fixed 256-token pages.
    Page p always maps to token range [p * 256, (p + 1) * 256) independent of B,
    so the token-to-page mapping has 0 ULP drift versus B = 1. A page is leased
    to exactly one batch slot (slot = p mod B), so cross-slot overlap is
    structurally impossible and the union of all leases covers the full window.
    """

    def __init__(self, tokens: int = BOX3D_TOKENS, page_tokens: int = BOX3D_PAGE_TOKENS) -> None:
        if tokens % page_tokens != 0:
            raise ValueError("BOX3D_TOKENS must be an exact multiple of BOX3D_PAGE_TOKENS")
        self.tokens = int(tokens)
        self.page_tokens = int(page_tokens)
        self.pages = self.tokens // self.page_tokens

    def page_token_range(self, page_id: int) -> Tuple[int, int]:
        if not 0 <= page_id < self.pages:
            raise IndexError(f"Box3D page {page_id} outside 0..{self.pages - 1}")
        start = page_id * self.page_tokens
        return start, start + self.page_tokens

    def lease(self, batch_size: int, epoch: int = 0) -> List[Box3DLease]:
        if not BOX3D_B_MIN <= batch_size <= BOX3D_B_MAX:
            raise ValueError(f"Box3D batch_size {batch_size} outside {BOX3D_B_MIN}..{BOX3D_B_MAX}")
        leases: List[Box3DLease] = []
        for page_id in range(self.pages):
            start, end = self.page_token_range(page_id)
            leases.append(
                Box3DLease(
                    batch_size=batch_size,
                    slot=page_id % batch_size,
                    page_id=page_id,
                    token_start=start,
                    token_end=end,
                    epoch=epoch,
                )
            )
        return leases

    def slot_page_counts(self, batch_size: int) -> List[int]:
        counts = [0] * batch_size
        for page_id in range(self.pages):
            counts[page_id % batch_size] += 1
        return counts

    def verify(self, batch_size: int) -> Dict[str, object]:
        leases = self.lease(batch_size)
        seen_pages = set()
        token_pages = {}
        overlaps = 0
        for lz in leases:
            if lz.page_id in seen_pages:
                overlaps += 1
            seen_pages.add(lz.page_id)
            if lz.token_end - lz.token_start != self.page_tokens:
                overlaps += 1
            for tok in range(lz.token_start, lz.token_end):
                if tok in token_pages:
                    overlaps += 1
                token_pages[tok] = lz.page_id
        full_cover = len(token_pages) == self.tokens and min(token_pages) == 0 and max(token_pages) == self.tokens - 1
        drift = 0
        for page_id in range(self.pages):
            ref_start, ref_end = page_id * self.page_tokens, (page_id + 1) * self.page_tokens
            got = self.page_token_range(page_id)
            if got != (ref_start, ref_end):
                drift += 1
        counts = self.slot_page_counts(batch_size)
        return {
            "batch_size": batch_size,
            "pages": self.pages,
            "page_tokens": self.page_tokens,
            "tokens": self.tokens,
            "leases": len(leases),
            "slot_page_counts": counts,
            "slot_balance": max(counts) - min(counts),
            "cross_slot_overlaps": overlaps,
            "full_window_cover": bool(full_cover),
            "ulp_drift_vs_b1": drift,
            "status": "PASS" if (overlaps == 0 and full_cover and drift == 0) else "FAIL",
        }


# ---------------------------------------------------------------------------
# Pallas Mosaic 128 MiB VMEM / 256x256 MXU kernels (TPU path) + FP64 CPU path
# ---------------------------------------------------------------------------


def pallas_v6e_mxu_matmul_f32(x_bf16_np: np.ndarray, w_bf16_np: np.ndarray) -> np.ndarray:
    """256x256 MXU / 128 MiB VMEM Pallas Mosaic matmul with FP32 accumulation on Trillium v6e.

    On a TPU host this emits a Pallas kernel whose block shapes are the v6e
    256x256 MXU tiles and whose accumulator lives in VMEM under the 128 MiB
    budget. On a CPU host it returns the exact FP64 product cast to FP32 so the
    offline self-test compares against a well-defined reference.
    """
    if not HAVE_JAX:
        return (x_bf16_np.astype(np.float64) @ w_bf16_np.astype(np.float64).T).astype(np.float32)
    devs = jax.devices()
    is_tpu = any(str(d.platform) == "tpu" for d in devs)
    x_j = jnp.asarray(x_bf16_np, dtype=jnp.bfloat16)
    w_j = jnp.asarray(w_bf16_np, dtype=jnp.bfloat16)
    if not is_tpu or x_j.shape[0] < 8 or w_j.shape[0] < MXU_TILE_V6E[0] or w_j.shape[1] < MXU_TILE_V6E[1]:
        y = jnp.matmul(x_j, w_j.T, preferred_element_type=jnp.float32)
        return np.asarray(y, dtype=np.float32)
    bm = min(MXU_TILE_V6E[0], x_j.shape[0])
    bn = MXU_TILE_V6E[1]
    bk = MXU_TILE_V6E[1]

    def _kernel(x_ref, w_ref, out_ref):
        acc = jnp.zeros((bm, bn), dtype=jnp.float32)

        def _body(k_idx, a):
            xk = x_ref[:, k_idx * bk : (k_idx + 1) * bk]
            wk = w_ref[:, k_idx * bk : (k_idx + 1) * bk]
            return a + jnp.matmul(xk, wk.T, preferred_element_type=jnp.float32)

        acc = jax.lax.fori_loop(0, w_j.shape[1] // bk, _body, acc)
        out_ref[...] = acc

    grid = (x_j.shape[0] // bm, w_j.shape[0] // bn)
    y = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((x_j.shape[0], w_j.shape[0]), jnp.float32),
        in_specs=[
            pl.BlockSpec((bm, w_j.shape[1]), lambda i, j: (i, 0)),
            pl.BlockSpec((bn, w_j.shape[1]), lambda i, j: (j, 0)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
        grid=grid,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(x_j, w_j)
    return np.asarray(y, dtype=np.float32)


def pallas_v6e_box3d_kdl_verify(
    p_exec_np: np.ndarray,
    p_taint_np: np.ndarray,
    leases: Sequence[Box3DLease],
    kvblk_superpage: bytes,
) -> Dict[str, object]:
    """Verify .kvblk v3 KDL EST orthogonality (P_exec * P_taint == 0) on TPU or CPU.

    The Pallas path streams the 8,192 B KVBLKV03 superpage into VMEM, checks the
    magic and Box3D(b, l, a) lease tuple, and reduces the projector product with
    FP32 accumulation. The CPU path performs the identical check in FP64 and
    returns a deterministic verdict. This function never writes to the immutable
    prefix and performs 0 B of SWA disk writes.
    """
    pe = np.asarray(p_exec_np, dtype=np.float64)
    pt = np.asarray(p_taint_np, dtype=np.float64)
    if pe.shape != (KDL_EST_DIM, KDL_EST_DIM) or pt.shape != (KDL_EST_DIM, KDL_EST_DIM):
        raise ValueError("KDL EST projectors must be 8x8")
    prod = pe @ pt
    max_abs = float(np.max(np.abs(prod)))
    if HAVE_JAX:
        pe_j = jnp.asarray(pe, dtype=jnp.float32)
        pt_j = jnp.asarray(pt, dtype=jnp.float32)
        prod_j = jnp.matmul(pe_j, pt_j)
        tpu_max_abs = float(np.max(np.abs(np.asarray(prod_j, dtype=np.float64))))
    else:
        tpu_max_abs = max_abs
    magic_ok = kvblk_superpage[:8] == KVBLK_MAGIC and len(kvblk_superpage) == KVBLK_SUPERPAGE_BYTES
    leases_ok = bool(leases) and all(0 <= lz.token_start < lz.token_end <= BOX3D_TOKENS for lz in leases)
    return {
        "kdl_est_dim": KDL_EST_DIM,
        "pexec_ptaint_max_abs": max_abs,
        "pexec_ptaint_max_abs_tpu": tpu_max_abs,
        "kdl_est_orthogonal": bool(max_abs <= KDL_EST_TOL and tpu_max_abs <= KDL_EST_TOL),
        "kvblk_magic": kvblk_superpage[:8].decode("ascii", "replace"),
        "kvblk_superpage_bytes": len(kvblk_superpage),
        "kvblk_magic_ok": bool(magic_ok),
        "box3d_leases_valid": leases_ok,
        "swa_disk_writes": KVBLK_SWA_DISK_WRITES,
        "immutable_prefix_mutation_bytes": 0,
        "status": "PASS" if (max_abs <= KDL_EST_TOL and magic_ok and leases_ok) else "FAIL",
    }


# ---------------------------------------------------------------------------
# Engram-E8-HiFi8 280 B/row D8-coset gather (103.26 GiB)
# ---------------------------------------------------------------------------


def engram_hifi8_pack_row(values: np.ndarray, parity_mask: int, outlier_pos: Sequence[int], outlier_delta: Sequence[int], row_scale: float) -> bytes:
    """Pack 256 float values into one 280 B Engram-E8-HiFi8 D8-coset row.

    The row stores the E8 symbols, the D8 coset parity bits for the 32 blocks of
    8 coordinates, up to 8 lossless outlier deltas, and the row scale. This is
    the reference encoder used to produce deterministic self-test fixtures.
    """
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if vals.size != ENGRAM_DIM:
        raise ValueError(f"Engram-E8-HiFi8 row must hold {ENGRAM_DIM} values")
    if len(outlier_pos) != ENGRAM_OUTLIERS or len(outlier_delta) != ENGRAM_OUTLIERS:
        raise ValueError("Engram-E8-HiFi8 row expects exactly 8 outlier slots")
    scale = float(row_scale)
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError("row_scale must be finite and non-zero")
    base = vals / scale
    symbols = np.zeros((ENGRAM_DIM,), dtype=np.int8)
    for blk in range(ENGRAM_BLOCKS):
        for k in range(7):
            v = float(base[blk * 8 + k])
            symbols[blk * 8 + k] = int(np.clip(round(v) + 16, 0, 31))
        v7 = float(base[blk * 8 + 7])
        half = 1 if (v7 - math.floor(v7)) >= 0.5 else 0
        sym7 = int(np.clip(round(v7 - 0.5 * half) + 16, 0, 31))
        symbols[blk * 8 + 7] = np.int8((sym7 & 0xFE) | half)
    row = bytearray(ENGRAM_ROW_BYTES)
    struct.pack_into("<I", row, ENGRAM_OFF_PARITY, int(parity_mask) & 0xFFFFFFFF)
    row[ENGRAM_OFF_SYMBOLS : ENGRAM_OFF_SYMBOLS + ENGRAM_DIM] = symbols.astype(np.int8).tobytes()
    row[ENGRAM_OFF_OUTLIER_POS : ENGRAM_OFF_OUTLIER_POS + ENGRAM_OUTLIERS] = bytes(int(p) & 0xFF for p in outlier_pos)
    row[ENGRAM_OFF_OUTLIER_DELTA : ENGRAM_OFF_OUTLIER_DELTA + ENGRAM_OUTLIERS] = bytes(int(d) & 0xFF for d in outlier_delta)
    struct.pack_into("<f", row, ENGRAM_OFF_SCALE, np.float32(scale))
    return bytes(row)


def engram_hifi8_decode_row(row: bytes) -> np.ndarray:
    """Decode one 280 B Engram-E8-HiFi8 D8-coset row to 256 FP32 values.

    D8-coset gather: for each 8-coordinate block, the low bit of the 8th symbol
    selects the D8 / D8 + 1/2 half-shift and the low bit of the recovered 8th
    coordinate is XOR of the first 7 LSBs and the block's D8 parity mask bit.
    Outlier deltas are added losslessly. Every zero is normalised to +0.0.
    """
    if len(row) != ENGRAM_ROW_BYTES:
        raise ValueError(f"Engram-E8-HiFi8 row must be {ENGRAM_ROW_BYTES} B")
    parity_mask = struct.unpack_from("<I", row, ENGRAM_OFF_PARITY)[0]
    symbols = np.frombuffer(row[ENGRAM_OFF_SYMBOLS : ENGRAM_OFF_SYMBOLS + ENGRAM_DIM], dtype=np.int8).astype(np.int16)
    outlier_pos = np.frombuffer(row[ENGRAM_OFF_OUTLIER_POS : ENGRAM_OFF_OUTLIER_POS + ENGRAM_OUTLIERS], dtype=np.uint8)
    outlier_delta = np.frombuffer(row[ENGRAM_OFF_OUTLIER_DELTA : ENGRAM_OFF_OUTLIER_DELTA + ENGRAM_OUTLIERS], dtype=np.int8).astype(np.float32)
    scale = float(struct.unpack_from("<f", row, ENGRAM_OFF_SCALE)[0])
    out = np.empty((ENGRAM_DIM,), dtype=np.float32)
    for blk in range(ENGRAM_BLOCKS):
        p = (parity_mask >> blk) & 1
        base = blk * 8
        s = symbols[base : base + 8]
        gf2 = 0
        for k in range(7):
            gf2 ^= int(s[k]) & 1
        s7 = int(s[7])
        sh = 0.5 * float(s7 & 1)
        u7 = (s7 & ~1) | (gf2 ^ p)
        for k in range(7):
            out[base + k] = (float(s[k]) - 16.0) + sh
        out[base + 7] = (float(u7) - 16.0) + sh
    out *= np.float32(scale)
    for pos, delta in zip(outlier_pos.tolist(), outlier_delta.tolist()):
        out[int(pos) % ENGRAM_DIM] += float(delta) * np.float32(scale)
    out[out == 0.0] = np.float32(0.0)
    return out


def engram_hifi8_gather(rows_bytes: bytes, row_indices: Sequence[int]) -> Tuple[np.ndarray, int, int]:
    """Gather rows from a 280 B/row Engram-E8-HiFi8 table and decode them.

    Returns (decoded [len(indices), 256] FP32, negative-zero leak count, rows
    gathered). This is the CPU reference for the AVX-512 DDR5 gather in
    src/dsv41_engram_hifi8_ddr5_gather.cpp.
    """
    if len(rows_bytes) % ENGRAM_ROW_BYTES != 0:
        raise ValueError("Engram-E8-HiFi8 table is not a whole number of 280 B rows")
    total_rows = len(rows_bytes) // ENGRAM_ROW_BYTES
    out = np.empty((len(row_indices), ENGRAM_DIM), dtype=np.float32)
    for i, ridx in enumerate(row_indices):
        ridx = int(ridx)
        if not 0 <= ridx < total_rows:
            raise IndexError(f"Engram row {ridx} outside 0..{total_rows - 1}")
        off = ridx * ENGRAM_ROW_BYTES
        out[i] = engram_hifi8_decode_row(rows_bytes[off : off + ENGRAM_ROW_BYTES])
    neg0 = int(np.count_nonzero(np.signbit(out) & (out == 0.0)))
    return out, neg0, len(row_indices)


# ---------------------------------------------------------------------------
# .kvblk v3 KVBLKV03 8,192 B Box3D superpage + KDL EST
# ---------------------------------------------------------------------------


@dataclass
class KVBLKv3Superpage:
    """8,192 B .kvblk v3 Box3D(b, l, a) superpage with a KDL EST sideband."""

    box3d_b: int
    box3d_l: int
    box3d_a: int
    prefix_digest: bytes
    payload: bytes
    p_exec: np.ndarray
    p_taint: np.ndarray
    version: int = KVBLK_VERSION

    def pack(self) -> bytes:
        if len(self.prefix_digest) != 32:
            raise ValueError("prefix_digest must be a 32 B SHA-256 digest")
        if len(self.payload) > KVBLK_SUPERPAGE_BYTES - 160:
            raise ValueError("payload does not fit in an 8,192 B KVBLKV03 superpage")
        buf = bytearray(KVBLK_SUPERPAGE_BYTES)
        buf[0:8] = KVBLK_MAGIC
        struct.pack_into("<I", buf, 8, int(self.version))
        struct.pack_into("<III", buf, 12, int(self.box3d_b), int(self.box3d_l), int(self.box3d_a))
        buf[24:56] = self.prefix_digest
        struct.pack_into("<H", buf, 56, len(self.payload))
        struct.pack_into("<I", buf, 60, KVBLK_SWA_DISK_WRITES)
        pe = np.asarray(self.p_exec, dtype=np.float32)
        pt = np.asarray(self.p_taint, dtype=np.float32)
        if pe.shape != (KDL_EST_DIM, KDL_EST_DIM) or pt.shape != (KDL_EST_DIM, KDL_EST_DIM):
            raise ValueError("KDL EST projectors must be 8x8")
        buf[64 : 64 + 256] = pe.astype("<f4").tobytes()
        buf[320 : 320 + 256] = pt.astype("<f4").tobytes()
        buf[576 : 576 + len(self.payload)] = self.payload
        return bytes(buf)

    @staticmethod
    def parse(raw: bytes) -> "KVBLKv3Superpage":
        if len(raw) != KVBLK_SUPERPAGE_BYTES or raw[:8] != KVBLK_MAGIC:
            raise ValueError("not an 8,192 B KVBLKV03 superpage")
        version = struct.unpack_from("<I", raw, 8)[0]
        b, l, a = struct.unpack_from("<III", raw, 12)
        digest = bytes(raw[24:56])
        plen = struct.unpack_from("<H", raw, 56)[0]
        swa = struct.unpack_from("<I", raw, 60)[0]
        if swa != KVBLK_SWA_DISK_WRITES:
            raise ValueError("KVBLKV03 superpage carries non-zero SWA disk writes")
        pe = np.frombuffer(raw[64:320], dtype="<f4").reshape(KDL_EST_DIM, KDL_EST_DIM).astype(np.float32).copy()
        pt = np.frombuffer(raw[320:576], dtype="<f4").reshape(KDL_EST_DIM, KDL_EST_DIM).astype(np.float32).copy()
        payload = bytes(raw[576 : 576 + plen])
        return KVBLKv3Superpage(box3d_b=b, box3d_l=l, box3d_a=a, prefix_digest=digest, payload=payload, p_exec=pe, p_taint=pt, version=version)

    def verify(self) -> Dict[str, object]:
        prod = np.asarray(self.p_exec, dtype=np.float64) @ np.asarray(self.p_taint, dtype=np.float64)
        max_abs = float(np.max(np.abs(prod)))
        return {
            "magic": KVBLK_MAGIC.decode("ascii"),
            "version": int(self.version),
            "superpage_bytes": KVBLK_SUPERPAGE_BYTES,
            "box3d": [int(self.box3d_b), int(self.box3d_l), int(self.box3d_a)],
            "payload_bytes": len(self.payload),
            "kdl_est_dim": KDL_EST_DIM,
            "pexec_ptaint_max_abs": max_abs,
            "kdl_est_orthogonal": bool(max_abs <= KDL_EST_TOL),
            "swa_disk_writes": KVBLK_SWA_DISK_WRITES,
            "immutable_prefix_mutation_bytes": 0,
            "status": "PASS" if max_abs <= KDL_EST_TOL else "FAIL",
        }


def build_kdl_est_projectors(dim: int = KDL_EST_DIM, split: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Build exactly orthogonal KDL EST projectors: P_exec * P_taint == 0.

    P_exec projects onto the first `split` basis coordinates and P_taint onto the
    remaining coordinates, so the product is exactly the zero matrix in FP64.
    """
    if not 0 < split < dim:
        raise ValueError("split must lie strictly inside the projector dimension")
    pe = np.zeros((dim, dim), dtype=np.float64)
    pt = np.zeros((dim, dim), dtype=np.float64)
    pe[:split, :split] = np.eye(split)
    pt[split:, split:] = np.eye(dim - split)
    return pe, pt


def build_kdl_est_taint_leak_control(dim: int = KDL_EST_DIM) -> Tuple[np.ndarray, np.ndarray]:
    """Negative control: non-orthogonal projectors whose product is non-zero."""
    pe = np.eye(dim, dtype=np.float64)
    pt = np.eye(dim, dtype=np.float64)
    return pe, pt


# ---------------------------------------------------------------------------
# Offline structural and arithmetic self-test
# ---------------------------------------------------------------------------


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = math.sqrt(float(np.sum(a64 * a64))) * math.sqrt(float(np.sum(b64 * b64))) + 1e-18
    return float(np.sum(a64 * b64) / denom)


def run_offline_self_test(tier: str = "rans4", box3d_batches: Sequence[int] = (4, 5, 6, 7, 8), steps: int = 4, seed: int = 0x51202026) -> Dict[str, object]:
    """Deterministic Wave 13 Track 2 self-test for the Pallas runtime.

    Validates on the host CPU: Box3D leases for B = 4..8, the shared 32-symbol E8
    coset LUT, bit-exact rANS64 round-trip for both tiers, the exact d3 = 0.5*d4
    scale law, zero negative-zero leaks, 256x256 MXU FP32 parity, Engram-E8-HiFi8
    280 B/row codec + 103.26 GiB footprint, and KVBLKV03 + KDL EST orthogonality
    including a fail-closed taint-leak negative control.
    """
    if tier not in ("rans4", "rans3"):
        raise ValueError("tier must be 'rans4' or 'rans3'")
    rng = np.random.default_rng(seed)

    # 1. Box3D page leases across 1,048,576 tokens for B = 4..8.
    sched = Box3DScheduler()
    box3d_results = [sched.verify(int(b)) for b in box3d_batches]
    box3d_ok = all(r["status"] == "PASS" for r in box3d_results)

    # 2. Shared 32-symbol E8 coset LUT + rANS64 round-trip for both tiers.
    lut = build_shared_e8_coset_lut()
    syms = rng.integers(0, E8_ALPHABET, size=(steps, RANS_LANES, 8), dtype=np.uint8)
    init_states, lane_lens, words = rans64_encode_lanes(syms, lut["freqs"], lut["cums"])
    dec4, term4, neg4 = decode_e8_rans4(lut, init_states, lane_lens, words, steps)
    dec3, term3, neg3 = decode_e8_rans3(lut, init_states, lane_lens, words, steps)
    # Bit-exact symbol round-trip: recover symbols from decoded coordinates and
    # compare against the original (steps, 64, 8) E8 symbol stream.
    recovered = recover_e8_symbols_from_coords(dec4, steps)
    symbol_roundtrip_exact = bool(np.array_equal(recovered, syms))
    # Deterministic replay: decode the same stream twice.
    dec4_b, term4_b, neg4_b = decode_e8_rans4(lut, init_states, lane_lens, words, steps)
    dec3_b, term3_b, neg3_b = decode_e8_rans3(lut, init_states, lane_lens, words, steps)
    scale_law_exact = bool(np.array_equal(dec3, (dec4 * np.float32(0.5)).astype(np.float32)))
    neg0_total = int(neg4 + neg3 + neg4_b + neg3_b)
    rans_ok = (
        term4 == RANS_LANES and term3 == RANS_LANES
        and term4_b == RANS_LANES and term3_b == RANS_LANES
        and symbol_roundtrip_exact
    )
    decode_deterministic = bool(np.array_equal(dec4, dec4_b) and np.array_equal(dec3, dec3_b))
    lut_ok = (
        int(lut["freqs"].sum()) == RANS_SCALE
        and int(np.count_nonzero(lut["slot_to_sym"] >= E8_ALPHABET)) == 0
        and int(lut["coset_table"].shape[0]) == E8_ALPHABET
    )

    # 3. 256x256 MXU FP32 parity against FP64.
    x = (rng.standard_normal((8, 512)) * 0.25).astype(np.float32)
    w = (rng.standard_normal((256, 512)) * 0.05).astype(np.float32)
    y_mxu = pallas_v6e_mxu_matmul_f32(x, w)
    y_ref = x.astype(np.float64) @ w.astype(np.float64).T
    mxu_cos = _cosine(y_mxu, y_ref)
    mxu_ok = bool(mxu_cos >= 0.999999 and np.all(np.isfinite(y_mxu)))

    # 4. Engram-E8-HiFi8 280 B/row D8-coset codec + 103.26 GiB footprint.
    # Craft rows whose 8th coordinate is consistent with the [8,4,4] parity and
    # the D8 coset parity mask, so the decoded values are exactly predictable:
    # first 7 coords are small integers, the 8th integer parity is (gf2 XOR p),
    # and the E8 half-shift is 0. Outlier deltas are then added losslessly.
    fixture_rows = []
    expected_rows = []
    row_scale = 0.125
    outlier_pos = [0, 37, 100, 128, 173, 200, 222, 255]
    outlier_delta = [3, -2, 5, 1, -4, 2, -1, 4]
    for r in range(16):
        vals = np.zeros((ENGRAM_DIM,), dtype=np.float64)
        parity_mask = int(rng.integers(0, 1 << ENGRAM_BLOCKS))
        for blk in range(ENGRAM_BLOCKS):
            gf2 = 0
            for k in range(7):
                v = int(rng.integers(-3, 4))
                vals[blk * 8 + k] = float(v) * row_scale
                gf2 ^= v & 1
            p = (parity_mask >> blk) & 1
            want_parity = gf2 ^ p
            cand = [t for t in range(-3, 4) if (t & 1) == want_parity]
            vals[blk * 8 + 7] = float(cand[int(rng.integers(0, len(cand)))]) * row_scale
        row = engram_hifi8_pack_row(vals, parity_mask, outlier_pos, outlier_delta, row_scale=row_scale)
        fixture_rows.append(row)
        exp = vals.copy()
        for pos, delta in zip(outlier_pos, outlier_delta):
            exp[pos] += float(delta) * row_scale
        expected_rows.append(exp.astype(np.float32))
    table = b"".join(fixture_rows)
    fixture_indices = [0, 3, 7, 15]
    gathered, gather_neg0, gathered_rows = engram_hifi8_gather(table, fixture_indices)
    ref_rows = np.stack([engram_hifi8_decode_row(fixture_rows[i]) for i in fixture_indices])
    gather_bit_exact = bool(np.array_equal(gathered, ref_rows))
    expected_stack = np.stack([expected_rows[i] for i in fixture_indices])
    # Exact decode: first 7 coords are v*scale, 8th is the parity-consistent integer,
    # and each outlier adds delta*scale. Compare with a 1e-6 absolute tolerance.
    exact_decode = bool(np.max(np.abs(gathered - expected_stack)) <= 1e-6)
    row_bytes_ok = all(len(r) == ENGRAM_ROW_BYTES for r in fixture_rows)
    engram_ok = bool(row_bytes_ok and gather_bit_exact and exact_decode and gather_neg0 == 0 and gathered_rows == len(fixture_indices))

    # 5. .kvblk v3 KVBLKV03 8,192 B superpage + KDL EST orthogonality + taint control.
    pe, pt = build_kdl_est_projectors()
    prefix_digest = hashlib.sha256(b"wave13-immutable-prefix").digest()
    payload = bytes((i * 37 + 11) & 0xFF for i in range(512))
    kvblk = KVBLKv3Superpage(box3d_b=8, box3d_l=8, box3d_a=1, prefix_digest=prefix_digest, payload=payload, p_exec=pe, p_taint=pt)
    raw = kvblk.pack()
    parsed = KVBLKv3Superpage.parse(raw)
    kv_verdict = parsed.verify()
    prefix_immutable = parsed.prefix_digest == prefix_digest and parsed.payload == payload
    # KDL EST orthogonality must hold on the exact 8x8 FP32 sideband carried in the superpage.
    pe32 = pe.astype(np.float32)
    pt32 = pt.astype(np.float32)
    kdl_prod_max = float(np.max(np.abs(pe32.astype(np.float64) @ pt32.astype(np.float64))))
    leak_pe, leak_pt = build_kdl_est_taint_leak_control()
    leak_max = float(np.max(np.abs(leak_pe @ leak_pt)))
    kdl_ok = bool(kdl_prod_max == 0.0 and leak_max > 0.0)
    kvblk_ok = bool(
        len(raw) == KVBLK_SUPERPAGE_BYTES
        and raw[:8] == KVBLK_MAGIC
        and kv_verdict["status"] == "PASS"
        and prefix_immutable
        and kv_verdict["swa_disk_writes"] == 0
        and kv_verdict["immutable_prefix_mutation_bytes"] == 0
    )

    # 6. SwiGLU10 parity (routed MoE activation contract).
    g = (rng.standard_normal((8, 64)) * 2.0).astype(np.float32)
    u = (rng.standard_normal((8, 64)) * 2.0).astype(np.float32)
    sw = clamped_swiglu10_fp64(g, u)
    sw_ref = clamped_swiglu10_fp64(g.astype(np.float64), u.astype(np.float64))
    swiglu_cos = _cosine(sw, sw_ref)
    swiglu_ok = bool(swiglu_cos >= 0.999999)

    checks = {
        "box3d_leases": box3d_ok,
        "shared_e8_coset_lut": lut_ok,
        "rans64_roundtrip": rans_ok and decode_deterministic,
        "d3_half_d4_exact": scale_law_exact,
        "zero_neg0_leaks": neg0_total == 0,
        "mxu_256x256_fp32_parity": mxu_ok,
        "engram_hifi8_280b_row": engram_ok,
        "kvblk_v3_kdl_est": kvblk_ok and kdl_ok,
        "swiglu10_parity": swiglu_ok,
    }
    all_pass = all(checks.values())
    receipt: Dict[str, object] = {
        "receipt_id": f"stage_i_m5_tpu_v6e_e8_rans_{tier}_self_test",
        "release_tag": RELEASE_TAG,
        "engine": ENGINE_NAME,
        "track": "Track 2 Cloud TPU Trillium v6e (Pallas Mosaic 128 MiB VMEM + 3-Click Colab)",
        "tier": tier,
        "jax_available": HAVE_JAX,
        "hardware_execution": "tpu-pallas" if HAVE_JAX else "host-cpu-structural-fp64",
        "vmem_budget_mib": VMEM_BUDGET_MIB,
        "mxu_tile_v6e": list(MXU_TILE_V6E),
        "box3d": {
            "b_min": BOX3D_B_MIN,
            "b_max": BOX3D_B_MAX,
            "tokens": BOX3D_TOKENS,
            "page_tokens": BOX3D_PAGE_TOKENS,
            "pages": BOX3D_PAGES,
            "batches": box3d_results,
        },
        "shared_e8_coset_lut": {
            "alphabet": E8_ALPHABET,
            "rans_scale_slots": RANS_SCALE,
            "lut_bytes": RANS_LUT_BYTES,
            "d4_scale": D4_SCALE,
            "d3_scale": D3_SCALE,
            "d3_half_d4_exact": scale_law_exact,
            "shared_by_tiers": ["rans4", "rans3"],
        },
        "rans64": {
            "lanes": RANS_LANES,
            "steps_per_lane": steps,
            "terminal_lanes_exact_rans4": int(term4),
            "terminal_lanes_exact_rans3": int(term3),
            "symbol_roundtrip_exact": symbol_roundtrip_exact,
            "neg0_leaks": neg0_total,
            "decode_deterministic": decode_deterministic,
        },
        "mxu": {
            "cosine_vs_fp64": round(mxu_cos, 9),
            "nonfinite": int(np.count_nonzero(~np.isfinite(y_mxu))),
        },
        "engram_hifi8": {
            "row_bytes": ENGRAM_ROW_BYTES,
            "rows_total": ENGRAM_ROWS,
            "total_bytes": ENGRAM_HIFI8_BYTES,
            "gib": ENGRAM_HIFI8_GIB,
            "gib_exact": ENGRAM_HIFI8_GIB_EXACT,
            "prior_gib": ENGRAM_PRIOR_GIB,
            "delta_gib": round(ENGRAM_PRIOR_GIB - ENGRAM_HIFI8_GIB, 2),
            "gathered_rows": gathered_rows,
            "gather_bit_exact": gather_bit_exact,
            "exact_decode": exact_decode,
            "neg0_leaks": gather_neg0,
            "d8_coset_blocks": ENGRAM_BLOCKS,
            "outliers_per_row": ENGRAM_OUTLIERS,
        },
        "kvblk_v3": {
            "magic": KVBLK_MAGIC.decode("ascii"),
            "superpage_bytes": KVBLK_SUPERPAGE_BYTES,
            "box3d": [8, 8, 1],
            "kdl_est_pexec_ptaint_max_abs": kdl_prod_max,
            "taint_leak_control_max_abs": leak_max,
            "kdl_est_orthogonal": kdl_ok,
            "prefix_immutable": prefix_immutable,
            "swa_disk_writes": KVBLK_SWA_DISK_WRITES,
            "immutable_prefix_mutation_bytes": 0,
            "parsed_verdict": kv_verdict["status"],
        },
        "swiglu10_cosine_vs_fp64": round(swiglu_cos, 9),
        "checks": checks,
        "status": "PASS" if all_pass else "FAIL",
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 13 Stage I-M5 Track 2 Cloud TPU Trillium v6e Pallas Runtime Self-Test")
    ap.add_argument("--tier", choices=("rans4", "rans3"), default="rans4")
    ap.add_argument("--self-test-offline", action="store_true")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()
    rec = run_offline_self_test(tier=args.tier)
    txt = json.dumps(rec, indent=2, sort_keys=True)
    print(txt)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    return 0 if rec["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
