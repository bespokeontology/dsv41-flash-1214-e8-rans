-- Copyright 2026 bespoke ontology (the kitchen) (https://bespokeontology.com)
-- Wave 14 (BO-OPEN-019 / CA-23) Lean 4 solution module.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

noncomputable section

namespace BespokeOntology.Wave14.BiopharmaMetrology

/-- Two-component endotype mixture variance decomposition:
    pooling responder endotype (weight w, mean mu1, var s1_sq) with non-responder
    umbrella cohort (weight 1 - w, mean mu2, var s2_sq) inflates total variance
    strictly by w * (1 - w) * (mu1 - mu2)^2. -/
def mixtureVariance (w mu1 mu2 s1_sq s2_sq : ℝ) : ℝ :=
  w * s1_sq + (1 - w) * s2_sq + w * (1 - w) * (mu1 - mu2) ^ 2

def withinEndotypeVariance (w s1_sq s2_sq : ℝ) : ℝ :=
  w * s1_sq + (1 - w) * s2_sq

/-- Challenge 1: Mixture variance inflation is strictly positive whenever
    0 < w < 1 and responder/non-responder endotype means differ (mu1 ≠ mu2). -/
def Prop_MixtureVarianceInflation : Prop :=
  ∀ (w mu1 mu2 s1_sq s2_sq : ℝ),
    0 < w → w < 1 → mu1 ≠ mu2 →
    withinEndotypeVariance w s1_sq s2_sq < mixtureVariance w mu1 mu2 s1_sq s2_sq

/-- Challenge 2: Radon-Nikodym conditioned signal-to-noise squared strictly exceeds
    pooled umbrella signal-to-noise squared when target-absent fraction (1 - w) > 0
    contributes zero treatment mean (mu2 = 0) and positive noise (s2_sq > 0). -/
def Prop_ConditionedSNRRescue : Prop :=
  ∀ (w mu1 s : ℝ),
    0 < w → w < 1 → 0 < mu1 → 0 < s →
    ((w * mu1) ^ 2) / (s ^ 2 + w * (1 - w) * mu1 ^ 2) < (mu1 ^ 2) / (s ^ 2)

/-- Challenge 3: Non-commutativity of sequential pathway projectors
    (Operator 1: TNFR2-sparing Treg preservation P_tnfr2; Operator 2: JAK1 IL-7/IL-15
    tissue-resident memory niche projection P_jak1) on 2x2 state space. -/
def Prop_RotationalOperatorNonCommutativity : Prop :=
  ∃ (P_tnfr2 P_jak1 : Matrix (Fin 2) (Fin 2) ℝ),
    P_tnfr2 * P_tnfr2 = P_tnfr2 ∧
    P_jak1 * P_jak1 = P_jak1 ∧
    P_tnfr2 * P_jak1 ≠ P_jak1 * P_tnfr2

/-- Challenge 4: Orthogonal Treg-preserving projection annihilates antiproliferative
    folate-blockade toxicity cross-term when P_treg * P_mtx_tox = 0. -/
def Prop_TregSparingOrthogonality : Prop :=
  ∀ {n : Type} [Fintype n] [DecidableEq n]
    (P_treg P_mtx_tox : Matrix n n ℝ),
    P_treg * P_mtx_tox = 0 →
    (P_treg * P_mtx_tox).trace = 0

theorem thm_mixture_variance_inflation : Prop_MixtureVarianceInflation := by
  intro w mu1 mu2 s1_sq s2_sq hw0 hw1 hne
  unfold withinEndotypeVariance mixtureVariance
  have hw : 0 < w * (1 - w) := mul_pos hw0 (sub_pos.mpr hw1)
  have hsq : 0 < (mu1 - mu2) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have hpos : 0 < w * (1 - w) * (mu1 - mu2) ^ 2 := mul_pos hw hsq
  linarith

theorem thm_conditioned_snr_rescue : Prop_ConditionedSNRRescue := by
  intro w mu1 s hw0 hw1 hmu hs
  have hmu2 : 0 < mu1 ^ 2 := sq_pos_of_pos hmu
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  have h1w : 0 < 1 - w := sub_pos.mpr hw1
  have h1pw : 0 < 1 + w := by linarith
  have hden1 : 0 < s ^ 2 + w * (1 - w) * mu1 ^ 2 := by positivity
  have hden2 : 0 < s ^ 2 := hs2
  rw [div_lt_div_iff₀ hden1 hden2]
  have hinner : 0 < s ^ 2 * (1 + w) + w * mu1 ^ 2 :=
    add_pos (mul_pos hs2 h1pw) (mul_pos hw0 hmu2)
  have hprod : 0 < mu1 ^ 2 * ((1 - w) * (s ^ 2 * (1 + w) + w * mu1 ^ 2)) :=
    mul_pos hmu2 (mul_pos h1w hinner)
  have hkey : mu1 ^ 2 * (s ^ 2 + w * (1 - w) * mu1 ^ 2) - (w * mu1) ^ 2 * s ^ 2
      = mu1 ^ 2 * ((1 - w) * (s ^ 2 * (1 + w) + w * mu1 ^ 2)) := by ring
  linarith

theorem thm_rotational_operator_noncommutativity : Prop_RotationalOperatorNonCommutativity := by
  let P : Matrix (Fin 2) (Fin 2) ℝ :=
    Matrix.of fun i j => if i = 0 ∧ j = 0 then (1 : ℝ) else 0
  let Q : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun _ _ => (1 / 2 : ℝ)
  refine ⟨P, Q, ?_, ?_, ?_⟩
  · ext i j
    rw [Matrix.mul_apply]
    fin_cases i <;> fin_cases j <;> simp [P]
  · ext i j
    rw [Matrix.mul_apply]
    fin_cases i <;> fin_cases j <;> simp [Q]
  · intro h
    have h01 := congr_fun (congr_fun h 0) 1
    simp [P, Q, Matrix.mul_apply] at h01

theorem thm_treg_sparing_orthogonality : Prop_TregSparingOrthogonality := by
  intro n _ _ P_treg P_mtx_tox h
  rw [h]
  simp

end BespokeOntology.Wave14.BiopharmaMetrology
