/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Stage L (`CA-24`, branch `stage-l-neon-2000p-50d-kdk-kdl`):
  Immutable `0444` Formal Specification for CSR-Grouped E8-RANS4 + SO(d) GEMM
  Algebraic Equivalence, Lossless Exponent-Factored BF16-to-FP16 Decomposition,
  Double-Buffered Ping-Pong DMA Non-Aliasing, and Arbitrary-M Speculative
  T=0 Greedy + T>0 KDL Radon-Nikodym Exact Marginal Invariance.

Toolchain Target : `leanprover/lean4:v4.35.0` + `Mathlib`
Kernel Audit     : `lake env .lake/build/bin/comparator --nanoda <NANODA_BIN> --solution Solution.lean`
Permitted Axioms : `propext`, `Quot.sound`, `Classical.choice` ONLY.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.GroupTheory.Perm.Basic

open scoped BigOperators Matrix

noncomputable section

namespace BespokeOntology.StageL

/-- Permutation matrix `P_pi` mapping routed token positions into contiguous CSR expert order. -/
def permMatrix {m : ℕ} (pi : Equiv.Perm (Fin m)) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun i j => if j = pi i then (1 : ℝ) else 0

/-- Exact IEEE-754 normal `BF16` value (`1` sign bit, `8` biased exponent bits, `7` mantissa bits). -/
def bf16NormalValue (s : Bool) (e m : ℕ) : ℝ :=
  (if s then (-1 : ℝ) else 1) * ((2 : ℝ) ^ ((e : ℤ) - 127)) * (1 + (m : ℝ) / 128)

/-- Exact IEEE-754 normal `FP16` value (`1` sign bit, `5` biased exponent bits, `10` mantissa bits). -/
def fp16NormalValue (s : Bool) (eFp16 mFp16 : ℕ) : ℝ :=
  (if s then (-1 : ℝ) else 1) * ((2 : ℝ) ^ ((eFp16 : ℤ) - 15)) * (1 + (mFp16 : ℝ) / 1024)

/-- Shifted biased `FP16` exponent when factoring `2^(eMax - 127 - 14)` from a `BF16` sub-vector. -/
def factoredFp16Exponent (e eMax : ℕ) : ℕ :=
  e + 29 - eMax

/-- Greedy speculative acceptance trajectory over `M` draft proposals: emits `targetArgmax i` for
    every position up to and including the first mismatch (or full `M`-token bonus). -/
def specGreedyEmit {V : Type} [DecidableEq V]
    (targetArgmax draft : ℕ → V) : ℕ → List V
  | 0 => [targetArgmax 0]
  | k + 1 =>
    if (specGreedyEmit targetArgmax draft k).length = k + 1 ∧ draft (k + 1) = targetArgmax k then
      specGreedyEmit targetArgmax draft k ++ [targetArgmax (k + 1)]
    else
      specGreedyEmit targetArgmax draft k

/-- Levi / Radon-Nikodym speculative marginal distribution under KDL-conditioned `p` and draft `q`. -/
def specRadonNikodymMarginal {V : Type} [Fintype V] (p q : V → ℝ) (v : V) : ℝ :=
  let alpha := ∑ u : V, min (p u) (q u)
  let resid := ∑ u : V, max 0 (p u - q u)
  if alpha = 1 then
    min (p v) (q v)
  else
    min (p v) (q v) + (1 - alpha) * (max 0 (p v - q v) / resid)

/-- Challenge 1: Token-permuted CSR bucketing followed by once-per-expert-tile `E8` + `SO(d)`
    orthogonal gauge decompression (`Q_e^T * Q_e = 1`) and inverse scatter equals exact per-token
    sequential expert accumulation across all `E` routed experts. -/
def Prop_CsrGroupedGemmAlgebraicEquivalence : Prop :=
  ∀ {E m d n : ℕ}
    (pi : Fin E → Equiv.Perm (Fin m))
    (X : Fin E → Matrix (Fin m) (Fin d) ℝ)
    (Q : Fin E → Matrix (Fin d) (Fin d) ℝ)
    (W : Fin E → Matrix (Fin d) (Fin n) ℝ),
    (∀ e : Fin E, (Q e)ᵀ * (Q e) = 1) →
    (∑ e : Fin E, (permMatrix (pi e))ᵀ * ((permMatrix (pi e) * X e) * ((Q e)ᵀ * (Q e * W e)))) =
      ∑ e : Fin E, X e * W e

/-- Challenge 2: Every `BF16` IEEE-754 normal operand with `m < 128` and `e ∈ [eMax - 13, eMax]`
    (`15 ≤ eMax ≤ 254`, so `scale_out = 2^(eMax - 127 - 14)` stays strictly normal FP32 with
    biased exponent `eMax - 14 ≥ 1`, eliminating `eMax = 14` zero-scale underflow) decomposes
    bit-exactly as `2^(eMax - 127 - 14) * fp16NormalValue` with strictly normal `FP16` exponent
    `1 ≤ eFp16 ≤ 30` and zero mantissa truncation (`8 * m < 1024`). -/
def Prop_ExponentFactoredBf16ToFp16Lossless : Prop :=
  ∀ (s : Bool) (e eMax m : ℕ),
    15 ≤ eMax → eMax ≤ 254 → eMax - 13 ≤ e → e ≤ eMax → m < 128 →
    let eFp16 := factoredFp16Exponent e eMax
    let mFp16 := 8 * m
    1 ≤ eFp16 ∧ eFp16 ≤ 30 ∧ mFp16 < 1024 ∧
      bf16NormalValue s e m =
        ((2 : ℝ) ^ ((eMax : ℤ) - 127 - 14)) * fp16NormalValue s eFp16 mFp16

/-- Challenge 3: Under alternating `(l mod 2)` HBM2 staging slots guarded by `ev_ready[l]` before
    `compute[l]` and `ev_consumed[l]` before `prefetch[l + 2]`, producer DMA writes and consumer
    kernel reads on the same physical staging slot are strictly disjoint across all layers. -/
def Prop_DoubleBufferedDmaNoAliasing : Prop :=
  ∀ (pStart pEnd cStart cEnd : ℕ → ℕ),
    (∀ l, pStart l ≤ pEnd l) →
    (∀ l, cStart l ≤ cEnd l) →
    (∀ l, pEnd l ≤ cStart l) →
    (∀ l, cEnd l ≤ pStart (l + 2)) →
    ∀ l1 l2 : ℕ, l1 % 2 = l2 % 2 →
      (pEnd l1 ≤ cStart l2 ∨ cEnd l2 ≤ pStart l1) ∧
      (l1 ≠ l2 → pEnd l1 ≤ pStart l2 ∨ pEnd l2 ≤ pStart l1)

/-- Challenge 4: For arbitrary draft length `M`, `T = 0` greedy prefix acceptance matches the
    `M = 1` exact greedy trajectory on every emitted index, and at `T > 0` Levi / Radon-Nikodym
    residual sampling under KDL-conditioned `p` satisfies marginal identity `π(v) = p(v)` for
    every vocabulary element `v`. -/
def Prop_SpecMGreedyAndKdlRadonNikodymExactness : Prop :=
  (∀ {V : Type} [DecidableEq V] (targetArgmax draft : ℕ → V) (M i : ℕ)
      (hi : i < (specGreedyEmit targetArgmax draft M).length),
      (specGreedyEmit targetArgmax draft M)[i]'hi = targetArgmax i) ∧
  (∀ {V : Type} [Fintype V] (p q : V → ℝ),
      (∀ v, 0 ≤ p v) → (∀ v, 0 ≤ q v) → (∑ v : V, p v = 1) →
      ∀ v : V, specRadonNikodymMarginal p q v = p v)

end BespokeOntology.StageL
