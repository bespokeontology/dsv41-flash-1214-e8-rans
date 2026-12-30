/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Stage L (`CA-24`, branch `stage-l-neon-2000p-50d-kdk-kdl`):
  Machine-checked Lean 4 v4.35.0 + Rust nanoda dual-kernel proofs of all four
  Stage L silicon speed and exactness invariants.
  Sole Author      : bespoke ontology (the kitchen) (https://bespokeontology.com)
  ORCID            : https://orcid.org/0009-0008-1719-5277
  References       : BO-OPEN-020 (DOI: 10.5281/zenodo.25681409),
                     Hayden (arXiv:2611.21749), BDL (arXiv:2605.10943).
  Zero bang (0x21), zero at (0x40), zero escape hatches.
-/

import Challenge
import Mathlib.Tactic.Linarith

open scoped BigOperators Matrix

noncomputable section

namespace BespokeOntology.StageL

private lemma permMatrix_transpose_mul_self {m : ℕ} (pi : Equiv.Perm (Fin m)) :
    (permMatrix pi)ᵀ * permMatrix pi = (1 : Matrix (Fin m) (Fin m) ℝ) := by
  ext i k
  simp only [Matrix.mul_apply, Matrix.transpose_apply, permMatrix, Matrix.of_apply,
    Matrix.one_apply]
  rw [Finset.sum_eq_single (pi.symm i)]
  · simp only [Equiv.apply_symm_apply, ↓reduceIte, one_mul]
    by_cases h : i = k
    · subst h; simp
    · have hne : k ≠ i := fun hk => h hk.symm
      simp [h, hne]
  · intro j _ hj
    have hne : i ≠ pi j := by
      intro h
      exact hj (pi.injective (by rw [Equiv.apply_symm_apply, h]))
    simp [hne]
  · intro hmem
    exact absurd (Finset.mem_univ (pi.symm i)) hmem

/-- Theorem 1: CSR-grouped token permutation and once-per-tile `SO(d)` orthogonal
    gauge decompression preserve exact per-token expert accumulation. -/
theorem thm_csr_grouped_gemm_algebraic_equivalence :
    Prop_CsrGroupedGemmAlgebraicEquivalence := by
  intro E m d n pi X Q W hQ
  refine Finset.sum_congr rfl ?_
  intro e _
  calc
    (permMatrix (pi e))ᵀ * ((permMatrix (pi e) * X e) * ((Q e)ᵀ * (Q e * W e)))
        = ((permMatrix (pi e))ᵀ * permMatrix (pi e)) * (X e * (((Q e)ᵀ * Q e) * W e)) := by
          simp only [Matrix.mul_assoc]
    _ = (1 : Matrix (Fin m) (Fin m) ℝ) * (X e * ((1 : Matrix (Fin d) (Fin d) ℝ) * W e)) := by
          rw [permMatrix_transpose_mul_self (pi e), hQ e]
    _ = X e * W e := by
          simp only [Matrix.one_mul]

/-- Theorem 2: Exponent-factored `BF16` to `FP16` sub-vector scaling is bit-exact
    with strictly normal `FP16` exponents and zero mantissa truncation. -/
theorem thm_exponent_factored_bf16_to_fp16_lossless :
    Prop_ExponentFactoredBf16ToFp16Lossless := by
  intro s e eMax m hMaxLo hMaxHi hELo hEHi hM
  dsimp only [factoredFp16Exponent, bf16NormalValue, fp16NormalValue]
  refine ⟨?_, ?_, ?_, ?_⟩
  · omega
  · omega
  · omega
  · have hExp : ((eMax : ℤ) - 127 - 14) + (((e + 29 - eMax : ℕ) : ℤ) - 15) = (e : ℤ) - 127 := by
      omega
    have hPow :
        ((2 : ℝ) ^ ((eMax : ℤ) - 127 - 14)) * ((2 : ℝ) ^ (((e + 29 - eMax : ℕ) : ℤ) - 15)) =
          (2 : ℝ) ^ ((e : ℤ) - 127) := by
      rw [← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0), hExp]
    have hMant : (1 + ((8 * m : ℕ) : ℝ) / 1024) = (1 + (m : ℝ) / 128) := by
      push_cast
      ring
    rw [hMant]
    calc
      (if s then (-1 : ℝ) else 1) * (2 : ℝ) ^ ((e : ℤ) - 127) * (1 + (m : ℝ) / 128)
          = (if s then (-1 : ℝ) else 1) *
              (((2 : ℝ) ^ ((eMax : ℤ) - 127 - 14)) *
               ((2 : ℝ) ^ (((e + 29 - eMax : ℕ) : ℤ) - 15))) *
              (1 + (m : ℝ) / 128) := by rw [hPow]
      _ = (2 : ℝ) ^ ((eMax : ℤ) - 127 - 14) *
            ((if s then (-1 : ℝ) else 1) *
             (2 : ℝ) ^ (((e + 29 - eMax : ℕ) : ℤ) - 15) *
             (1 + (m : ℝ) / 128)) := by ring

private lemma dma_chain_even_step
    (pStart pEnd cStart cEnd : ℕ → ℕ)
    (hp : ∀ l, pStart l ≤ pEnd l)
    (hc : ∀ l, cStart l ≤ cEnd l)
    (hpc : ∀ l, pEnd l ≤ cStart l)
    (hcp : ∀ l, cEnd l ≤ pStart (l + 2)) :
    ∀ k l : ℕ, cEnd l ≤ pStart (l + 2 * (k + 1)) := by
  intro k
  induction k with
  | zero =>
    intro l
    simpa using hcp l
  | succ k ih =>
    intro l
    have h1 : cEnd l ≤ pStart (l + 2 * (k + 1)) := ih l
    have h2 : pStart (l + 2 * (k + 1)) ≤ pEnd (l + 2 * (k + 1)) := hp _
    have h3 : pEnd (l + 2 * (k + 1)) ≤ cStart (l + 2 * (k + 1)) := hpc _
    have h4 : cStart (l + 2 * (k + 1)) ≤ cEnd (l + 2 * (k + 1)) := hc _
    have h5 : cEnd (l + 2 * (k + 1)) ≤ pStart (l + 2 * (k + 1) + 2) := hcp _
    have hEq : l + 2 * (k + 1) + 2 = l + 2 * (k + 1 + 1) := by omega
    rw [hEq] at h5
    omega

/-- Theorem 3: Alternating `(l mod 2)` double-buffered HBM2 staging slots never alias
    between producer DMA writes and consumer kernel reads across any layer pair. -/
theorem thm_double_buffered_dma_no_aliasing :
    Prop_DoubleBufferedDmaNoAliasing := by
  intro pStart pEnd cStart cEnd hp hc hpc hcp l1 l2 hmod
  have hchain := dma_chain_even_step pStart pEnd cStart cEnd hp hc hpc hcp
  rcases lt_trichotomy l1 l2 with hlt | heq | hgt
  · have hk : ∃ k : ℕ, l2 = l1 + 2 * (k + 1) := ⟨(l2 - l1) / 2 - 1, by omega⟩
    rcases hk with ⟨k, rfl⟩
    have hce : cEnd l1 ≤ pStart (l1 + 2 * (k + 1)) := hchain k l1
    have h1 : pEnd l1 ≤ cStart l1 := hpc l1
    have h2 : cStart l1 ≤ cEnd l1 := hc l1
    have h3 : pStart (l1 + 2 * (k + 1)) ≤ pEnd (l1 + 2 * (k + 1)) := hp _
    have h4 : pEnd (l1 + 2 * (k + 1)) ≤ cStart (l1 + 2 * (k + 1)) := hpc _
    refine ⟨Or.inl (by omega), fun _ => Or.inl (by omega)⟩
  · subst heq
    refine ⟨Or.inl (hpc l1), fun hne => False.elim (hne rfl)⟩
  · have hk : ∃ k : ℕ, l1 = l2 + 2 * (k + 1) := ⟨(l1 - l2) / 2 - 1, by omega⟩
    rcases hk with ⟨k, rfl⟩
    have hce : cEnd l2 ≤ pStart (l2 + 2 * (k + 1)) := hchain k l2
    have h1 : pEnd l2 ≤ cStart l2 := hpc l2
    have h2 : cStart l2 ≤ cEnd l2 := hc l2
    refine ⟨Or.inr hce, fun _ => Or.inr (by omega)⟩

private lemma min_add_pos_diff (a b : ℝ) : min a b + max 0 (a - b) = a := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, max_eq_left (by linarith)]
    ring
  · rw [min_eq_right h, max_eq_right (by linarith)]
    ring

/-- Theorem 4: Arbitrary-M speculative greedy prefix matches `M = 1` on every emitted
    index, and `T > 0` Levi / Radon-Nikodym residual sampling preserves exact `p(v)`. -/
theorem thm_spec_m_greedy_and_kdl_radon_nikodym_exactness :
    Prop_SpecMGreedyAndKdlRadonNikodymExactness := by
  constructor
  · intro V _ targetArgmax draft M
    induction M with
    | zero =>
      intro i hi
      simp only [specGreedyEmit, List.length_singleton] at hi ⊢
      have hi0 : i = 0 := by omega
      subst hi0
      rfl
    | succ k ih =>
      intro i hi
      by_cases hcond :
          (specGreedyEmit targetArgmax draft k).length = k + 1 ∧
            draft (k + 1) = targetArgmax k
      · have heqList :
            specGreedyEmit targetArgmax draft (k + 1) =
              specGreedyEmit targetArgmax draft k ++ [targetArgmax (k + 1)] := by
          simp only [specGreedyEmit, if_pos hcond]
        simp only [heqList] at hi ⊢
        rw [List.length_append, List.length_singleton] at hi
        by_cases hlt : i < (specGreedyEmit targetArgmax draft k).length
        · rw [List.getElem_append_left hlt]
          exact ih i hlt
        · have heq : i = (specGreedyEmit targetArgmax draft k).length := by omega
          have hidx : i - (specGreedyEmit targetArgmax draft k).length = 0 := by omega
          rw [List.getElem_append_right (Nat.le_of_not_lt hlt)]
          simp only [hidx, List.getElem_singleton]
          rw [heq, hcond.1]
      · have heqList :
            specGreedyEmit targetArgmax draft (k + 1) =
              specGreedyEmit targetArgmax draft k := by
          simp only [specGreedyEmit, if_neg hcond]
        simp only [heqList] at hi ⊢
        exact ih i hi
  · intro V _ p q _ _ hsum v
    dsimp only [specRadonNikodymMarginal]
    have hsplit :
        (∑ u : V, min (p u) (q u)) + (∑ u : V, max 0 (p u - q u)) = 1 := by
      rw [← Finset.sum_add_distrib]
      calc
        ∑ u : V, (min (p u) (q u) + max 0 (p u - q u)) = ∑ u : V, p u :=
          Finset.sum_congr rfl (fun u _ => min_add_pos_diff (p u) (q u))
        _ = 1 := hsum
    split_ifs with halpha
    · have hres0 : ∑ u : V, max 0 (p u - q u) = 0 := by linarith
      have hall : ∀ u ∈ (Finset.univ : Finset V), max 0 (p u - q u) = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun u _ => le_max_left 0 (p u - q u))).mp hres0
      have hv0 : max 0 (p v - q v) = 0 := hall v (Finset.mem_univ v)
      have hmv := min_add_pos_diff (p v) (q v)
      linarith
    · have hres : ∑ u : V, max 0 (p u - q u) = 1 - ∑ u : V, min (p u) (q u) := by
        linarith
      have hne : (1 - ∑ u : V, min (p u) (q u)) ≠ 0 := sub_ne_zero.mpr (Ne.symm halpha)
      rw [hres]
      have hcancel :
          (1 - ∑ u : V, min (p u) (q u)) *
            (max 0 (p v - q v) / (1 - ∑ u : V, min (p u) (q u))) = max 0 (p v - q v) :=
        mul_div_cancel₀ (max 0 (p v - q v)) hne
      rw [hcancel]
      exact min_add_pos_diff (p v) (q v)

end BespokeOntology.StageL
