import Challenge

open StageM.BO021

/- Stage M BO-OPEN-021: pure Lean 4 core proofs of the six contract theorems.
   Zero sorry, zero custom axioms, zero unsafe, zero bang (0x21), zero at (0x40). -/

theorem thm_kdl_background_mtx_type2_attenuation
    (deltaTrue v s qN qD cN cD : Nat)
    (hDelta : 0 < deltaTrue) (hv : 0 < v) (hs : 0 < s)
    (hqD : 0 < qD) (hqN : 0 < qN) (hqLe : qN ≤ qD)
    (hcD : 0 < cD) (hcN : 0 < cN) (hcLt : cN < cD) :
    ratioLt (zPoolSqNum deltaTrue qN cN) (zPoolSqDen qD cD v s)
            (zCondSqNum deltaTrue) (zCondSqDen v) ∧
    0 < zPoolSqNum deltaTrue qN cN ∧
    0 < zPoolSqDen qD cD v s ∧
    0 < zCondSqNum deltaTrue ∧
    0 < zCondSqDen v := by
  have hq2 : qN ^ 2 ≤ qD ^ 2 := Nat.pow_le_pow_left hqLe 2
  have hc2 : cN ^ 2 < cD ^ 2 := Nat.pow_lt_pow_left hcLt (by decide : 2 ≠ 0)
  have hprod : qN ^ 2 * cN ^ 2 < qD ^ 2 * cD ^ 2 :=
    Nat.mul_lt_mul_of_le_of_lt hq2 hc2 (Nat.pow_pos hqD)
  have hstep1 : qN ^ 2 * cN ^ 2 * v < qD ^ 2 * cD ^ 2 * v :=
    Nat.mul_lt_mul_of_pos_right hprod hv
  have hqdc : 0 < qD ^ 2 * cD ^ 2 := Nat.mul_pos (Nat.pow_pos hqD) (Nat.pow_pos hcD)
  have hstep2 : qD ^ 2 * cD ^ 2 * v < qD ^ 2 * cD ^ 2 * (v + s) :=
    Nat.mul_lt_mul_of_pos_left (Nat.lt_add_of_pos_right hs) hqdc
  have hstep3 : qN ^ 2 * cN ^ 2 * v < qD ^ 2 * cD ^ 2 * (v + s) :=
    Nat.lt_trans hstep1 hstep2
  have hd2 : 0 < deltaTrue ^ 2 := Nat.pow_pos hDelta
  have hmain : deltaTrue ^ 2 * (qN ^ 2 * cN ^ 2 * v) <
      deltaTrue ^ 2 * (qD ^ 2 * cD ^ 2 * (v + s)) :=
    Nat.mul_lt_mul_of_pos_left hstep3 hd2
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold ratioLt zPoolSqNum zPoolSqDen zCondSqNum zCondSqDen
    simpa [Nat.mul_assoc] using hmain
  · unfold zPoolSqNum
    exact Nat.mul_pos (Nat.mul_pos (Nat.pow_pos hDelta) (Nat.pow_pos hqN)) (Nat.pow_pos hcN)
  · unfold zPoolSqDen
    exact Nat.mul_pos hqdc (by omega : 0 < v + s)
  · unfold zCondSqNum
    exact Nat.pow_pos hDelta
  · unfold zCondSqDen
    exact hv

theorem thm_trough_conditioned_ada_simpson_reversal :
    hrEq H1Cell ∧ hrEq L2Cell ∧ hrLt (poolCell L2Cell H1Cell) := by
  unfold hrEq hrLt poolCell L2Cell H1Cell
  decide

theorem thm_active_toxicity_unblinding_vas_divergence
    (pAEM pAEP deltaU : Int)
    (hAE : pAEP < pAEM) (hU : deltaU ≠ 0) :
    vasShift 0 pAEM pAEP deltaU ≠ 0 ∧
    (0 < deltaU → 0 < vasShift 0 pAEM pAEP deltaU) ∧
    (deltaU < 0 → vasShift 0 pAEM pAEP deltaU < 0) := by
  have hDiffPos : 0 < pAEM - pAEP := by omega
  have hDiff : pAEM - pAEP ≠ 0 := by omega
  have hProd : (pAEM - pAEP) * deltaU ≠ 0 := Int.mul_ne_zero hDiff hU
  refine ⟨?_, ?_, ?_⟩
  · unfold vasShift
    rw [Int.zero_add]
    exact hProd
  · intro hPos
    have h := Int.mul_pos hDiffPos hPos
    unfold vasShift
    rw [Int.zero_add]
    exact h
  · intro hNeg
    have h := Int.mul_neg_of_pos_of_neg hDiffPos hNeg
    unfold vasShift
    rw [Int.zero_add]
    exact h

theorem thm_normal_platelet_mucosal_epistaxis_hazard
    (hPlt : Nat → Nat) (hPltNormal : hPlt 0 = 0)
    (base cPG cOH : Nat) (hBase : 0 < base) (hPG : 0 < cPG) (hOH : 0 < cOH)
    (pg oh uri : Nat) :
    hEpistaxis hPlt base cPG cOH 0 pg oh uri = hMuc base cPG cOH pg oh uri ∧
    0 < hMuc base cPG cOH pg oh uri ∧
    (∀ pg2 : Nat, pg < pg2 →
      hEpistaxis hPlt base cPG cOH 0 pg oh uri <
      hEpistaxis hPlt base cPG cOH 0 pg2 oh uri) ∧
    (∀ oh2 : Nat, oh < oh2 →
      hEpistaxis hPlt base cPG cOH 0 pg oh uri <
      hEpistaxis hPlt base cPG cOH 0 pg oh2 uri) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [hEpistaxis, hPltNormal]
  · simp [hMuc]
    omega
  · intro pg2 hpg
    have hstep : cPG * pg < cPG * pg2 := Nat.mul_lt_mul_of_pos_left hpg hPG
    simp [hEpistaxis, hPltNormal, hMuc]
    omega
  · intro oh2 hoh
    have hstep : cOH * oh < cOH * oh2 := Nat.mul_lt_mul_of_pos_left hoh hOH
    simp [hEpistaxis, hPltNormal, hMuc]
    omega

theorem thm_cfr20157_boxed_warning_zero_benefit_contraindication_collapse
    (DeltaB DeltaR : Omega → Int)
    (hSection11 : 0 < DeltaR Omega.o11 ∧ DeltaR Omega.o11 < DeltaB Omega.o11)
    (_hRestPos : ∀ x : Omega, inRest x → DeltaB x ≤ 0 → 0 < DeltaR x) :
    omegaSplit ∧
    (¬ (∀ x : Omega, DeltaR x > max 0 (DeltaB x))) ∧
    (∀ S : Omega → Prop, (∀ x, S x → inRest x) →
      (∀ x, S x → DeltaB x ≤ 0) →
      (∀ x, S x → 0 < DeltaR x) →
      (∀ x, S x → DeltaR x > max 0 (DeltaB x) ∧ max 0 (DeltaB x) = 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro x
      cases x with
      | o11 => left; rfl
      | o12 => right; left; rfl
      | o13 => right; right; left; rfl
      | o14 => right; right; right; rfl
    · intro x h
      cases x <;> simp [inOmega11, inRest] at h
  · intro hAll
    have hAt := hAll Omega.o11
    have hMax : max 0 (DeltaB Omega.o11) = DeltaB Omega.o11 :=
      Int.max_eq_right (by omega : (0 : Int) ≤ DeltaB Omega.o11)
    rw [hMax] at hAt
    omega
  · intro S hSub hBnonpos hRpos x hx
    have hBle : DeltaB x ≤ 0 := hBnonpos x hx
    have hRpos' : 0 < DeltaR x := hRpos x hx
    have hMax : max 0 (DeltaB x) = 0 := Int.max_eq_left hBle
    exact ⟨by rw [hMax]; exact hRpos', hMax⟩

theorem thm_bo021_vmk_e8_povm_clinical_case_bridge
    (p : CaseParams) (h : CaseHypotheses p) :
    CaseConclusions p := by
  unfold CaseHypotheses at h
  rcases h with ⟨h1, h3, h4, h5, hRest, hMse⟩
  rcases h1 with ⟨hDelta, hv, hs, hqD, hqN, hqLe, hcD, hcN, hcLt⟩
  rcases h3 with ⟨hAE, hU⟩
  rcases h4 with ⟨hPltNormal, hBase, hPG, hOH⟩
  rcases hMse with ⟨hVar, hCaseBias, hRawBias⟩
  unfold CaseConclusions
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact thm_kdl_background_mtx_type2_attenuation p.deltaTrue p.v p.s p.qN p.qD p.cN p.cD
      hDelta hv hs hqD hqN hqLe hcD hcN hcLt
  · exact thm_trough_conditioned_ada_simpson_reversal
  · exact thm_active_toxicity_unblinding_vas_divergence p.pAEM p.pAEP p.deltaU hAE hU
  · exact thm_normal_platelet_mucosal_epistaxis_hazard p.hPlt hPltNormal p.base p.cPG p.cOH
      hBase hPG hOH p.pg p.oh p.uri
  · exact thm_cfr20157_boxed_warning_zero_benefit_contraindication_collapse p.DeltaB p.DeltaR h5 hRest
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · decide
    · decide
    · decide
    · decide
    · intro d
      refine ⟨rfl, Nat.pow_pos (by decide : 0 < 2), ?_⟩
      unfold ratioEq vmkAlphaDen vmkM
      rw [Nat.mul_assoc]
    · unfold mse
      rw [hCaseBias]
      simp
      have hbias : 0 < p.rawBias * p.rawBias := Nat.mul_pos hRawBias hRawBias
      omega
