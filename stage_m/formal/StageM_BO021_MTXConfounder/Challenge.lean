set_option autoImplicit false
namespace StageM.BO021

/-- Cross-multiplied strict order of nonnegative rational ratios. -/
def ratioLt (an ad bn bd : Nat) : Prop := an * bd < bn * ad

/-- Cross-multiplied equality of nonnegative rational ratios. -/
def ratioEq (an ad bn bd : Nat) : Prop := an * bd = bn * ad

/- ## Theorem 1: non-commuting background MTX Type II attenuation -/

/-- Conditioned z-statistic squared numerator over conditioned variance `v`. -/
def zCondSqNum (deltaTrue : Nat) : Nat := deltaTrue ^ 2
def zCondSqDen (v : Nat) : Nat := v

/-- Pooled z-statistic squared numerator under attenuation factor `qN / qD`,
    ceiling censorship `cN / cD`, and additive background MTX dropout variance `s`. -/
def zPoolSqNum (deltaTrue qN cN : Nat) : Nat := deltaTrue ^ 2 * qN ^ 2 * cN ^ 2
def zPoolSqDen (qD cD v s : Nat) : Nat := qD ^ 2 * cD ^ 2 * (v + s)

/-- Theorem 1: non-commuting background MTX (`q in (0,1]`, `s > 0`, `c in (0,1)`)
    strictly contracts pooled z-statistic magnitude under genuine efficacy `deltaTrue > 0`. -/
def thm_kdl_background_mtx_type2_attenuation : Prop :=
  ∀ (deltaTrue v s qN qD cN cD : Nat),
    0 < deltaTrue → 0 < v → 0 < s →
    0 < qD → 0 < qN → qN ≤ qD →
    0 < cD → 0 < cN → cN < cD →
    ratioLt (zPoolSqNum deltaTrue qN cN) (zPoolSqDen qD cD v s)
            (zCondSqNum deltaTrue) (zCondSqDen v) ∧
    0 < zPoolSqNum deltaTrue qN cN ∧
    0 < zPoolSqDen qD cD v s ∧
    0 < zCondSqNum deltaTrue ∧
    0 < zCondSqDen v

/- ## Theorem 2: trough-conditioned ADA Simpson reversal -/

/-- A treatment-stratum event/person-time table. -/
structure Cell where
  eM : Nat
  tM : Nat
  eP : Nat
  tP : Nat

/-- Conditional MTX hazard equals PBO hazard in a stratum. -/
def hrEq (c : Cell) : Prop := c.eM * c.tP = c.eP * c.tM

/-- Conditional MTX hazard is lower than PBO hazard in a stratum. -/
def hrLt (c : Cell) : Prop := c.eM * c.tP < c.eP * c.tM

/-- Pool two strata by summing events and person-time. -/
def poolCell (a b : Cell) : Cell :=
  ⟨a.eM + b.eM, a.tM + b.tM, a.eP + b.eP, a.tP + b.tP⟩

/-- Sub-therapeutic trough / MHC-II stratum: high baseline ADA hazard,
    equal conditional hazard on MTX and PBO. -/
def L2Cell : Cell := ⟨30, 100, 30, 100⟩

/-- Therapeutic-trough / MHC-I stratum: low baseline ADA hazard,
    MTX receives more person-time and conditional hazard is exactly null. -/
def H1Cell : Cell := ⟨30, 300, 10, 100⟩

/-- Theorem 2: pooling sub-therapeutic trough / MHC-II and therapeutic-trough
    MHC-I strata yields apparent MTX ADA protection though `HR_cond = 1` in `Pi_MHC1`. -/
def thm_trough_conditioned_ada_simpson_reversal : Prop :=
  hrEq H1Cell ∧ hrEq L2Cell ∧ hrLt (poolCell L2Cell H1Cell)

/- ## Theorem 3: active-arm toxicity unblinding VAS divergence -/

/-- Expected composite VAS shift under biological null `bioNull`, active-arm
    adverse-event excess `pAEM - pAEP`, and unblinding shift `deltaU`. -/
def vasShift (bioNull pAEM pAEP deltaU : Int) : Int :=
  bioNull + (pAEM - pAEP) * deltaU

/-- Theorem 3: active-arm adverse-event excess `pAE(MTX) > pAE(PBO)` coupled
    with nonzero unblinding shift `deltaU` induces a nonzero expected composite
    score shift under exact biological biomarker null. -/
def thm_active_toxicity_unblinding_vas_divergence : Prop :=
  ∀ (pAEM pAEP deltaU : Int),
    pAEP < pAEM → deltaU ≠ 0 →
    vasShift 0 pAEM pAEP deltaU ≠ 0 ∧
    (0 < deltaU → 0 < vasShift 0 pAEM pAEP deltaU) ∧
    (deltaU < 0 → vasShift 0 pAEM pAEP deltaU < 0)

/- ## Theorem 4: normal-platelet mucosal epistaxis hazard -/

/-- Mucosal epithelial microvascular hemorrhage hazard as a function of
    cumulative MTX-PG, 7-OH-MTX, and URI shear. -/
def hMuc (base cPG cOH : Nat) (pg oh uri : Nat) : Nat :=
  base + cPG * pg + cOH * oh + uri

/-- Total epistaxis hazard: platelet term plus mucosal term. -/
def hEpistaxis (hPlt : Nat → Nat) (base cPG cOH : Nat)
    (plt pg oh uri : Nat) : Nat :=
  hPlt plt + hMuc base cPG cOH pg oh uri

/-- Theorem 4: `h_epistaxis = h_plt(PLT) + h_muc(MTX_PG, 7OH_MTX, URI_shear)`;
    conditioning on normal platelets (`h_plt = 0`) leaves `h_muc > 0` and strictly increasing. -/
def thm_normal_platelet_mucosal_epistaxis_hazard : Prop :=
  ∀ (hPlt : Nat → Nat) (_hPltNormal : hPlt 0 = 0)
    (base cPG cOH : Nat) (_hBase : 0 < base) (_hPG : 0 < cPG) (_hOH : 0 < cOH)
    (pg oh uri : Nat),
    hEpistaxis hPlt base cPG cOH 0 pg oh uri = hMuc base cPG cOH pg oh uri ∧
    0 < hMuc base cPG cOH pg oh uri ∧
    (∀ pg2 : Nat, pg < pg2 →
      hEpistaxis hPlt base cPG cOH 0 pg oh uri <
      hEpistaxis hPlt base cPG cOH 0 pg2 oh uri) ∧
    (∀ oh2 : Nat, oh < oh2 →
      hEpistaxis hPlt base cPG cOH 0 pg oh uri <
      hEpistaxis hPlt base cPG cOH 0 pg oh2 uri)

/- ## Theorem 5: CFR 201.57 Boxed Warning vs Contraindication partition -/

/-- Indication partition: `o11` is Section 1.1 Adult RA; `o12`, `o13`, `o14`
    are the rest of the indication space. -/
inductive Omega where
  | o11
  | o12
  | o13
  | o14
def inOmega11 (x : Omega) : Prop := x = Omega.o11
def inRest (x : Omega) : Prop :=
  x = Omega.o12 ∨ x = Omega.o13 ∨ x = Omega.o14

/-- `Omega` is the disjoint union of `Omega_1_1` and `Omega_1_2_to_1_4`. -/
def omegaSplit : Prop :=
  (∀ x : Omega, inOmega11 x ∨ inRest x) ∧
  (∀ x : Omega, ¬ (inOmega11 x ∧ inRest x))

/-- Theorem 5: `21 CFR 201.57(c)(1)` Boxed Warning versus `21 CFR 201.57(c)(5)`
    Contraindication partition over `Omega = Omega_1_1 disjoint_union Omega_1_2_to_1_4`.
    Positive combination benefit on `Omega_1_1` blocks a drug-wide Section 4
    contraindication (`Section 4: None`); on `S subseteq Omega_1_2_to_1_4` with
    `Delta_B <= 0` and `Delta_R > 0`, the risk-benefit inequality collapses to
    `Delta_R > max 0 Delta_B = 0`. -/
def thm_cfr20157_boxed_warning_zero_benefit_contraindication_collapse : Prop :=
  ∀ (DeltaB DeltaR : Omega → Int)
    (_hSection11 : 0 < DeltaR Omega.o11 ∧ DeltaR Omega.o11 < DeltaB Omega.o11)
    (_hRestPos : ∀ x : Omega, inRest x → DeltaB x ≤ 0 → 0 < DeltaR x),
    omegaSplit ∧
    (¬ (∀ x : Omega, DeltaR x > max 0 (DeltaB x))) ∧
    (∀ S : Omega → Prop, (∀ x, S x → inRest x) →
      (∀ x, S x → DeltaB x ≤ 0) →
      (∀ x, S x → 0 < DeltaR x) →
      (∀ x, S x → DeltaR x > max 0 (DeltaB x) ∧ max 0 (DeltaB x) = 0))

/- ## Theorem 6: E8 / 2E8 Venkov POVM, VMK collectivity, and Case MSE bridge -/

/-- Total E8 / 2E8 quotient cosets: `1 + 120 + 135 = 256`. -/
def e8Total : Nat := 1 + 120 + 135

/-- Shell-1 POVM outcome count. -/
def e8Shell1POVM : Nat := 120

/-- Shell-2 PVM frame count. -/
def e8Shell2PVM : Nat := 135

/-- Finitary von Mises-Kolmogorov place-selection multiplicity budget. -/
def vmkM (d : Nat) : Nat := 8 * d

/-- Scaled VMK significance denominator `2^(8d) * alphaDen`. -/
def vmkAlphaDen (alphaDen d : Nat) : Nat := 2 ^ (8 * d) * alphaDen

/-- Mean squared error as variance plus squared bias. -/
def mse (var bias : Nat) : Nat := var + bias * bias

/-- Parameters of the BO-OPEN-021 clinical case bridge. -/
structure CaseParams where
  deltaTrue : Nat
  v : Nat
  s : Nat
  qN : Nat
  qD : Nat
  cN : Nat
  cD : Nat
  pAEM : Int
  pAEP : Int
  deltaU : Int
  hPlt : Nat → Nat
  base : Nat
  cPG : Nat
  cOH : Nat
  pg : Nat
  oh : Nat
  uri : Nat
  DeltaB : Omega → Int
  DeltaR : Omega → Int
  alphaNum : Nat
  alphaDen : Nat
  d : Nat
  caseVar : Nat
  caseBias : Nat
  rawVar : Nat
  rawBias : Nat

/-- Hypotheses of Theorems 1-5 plus the SO(d) + E8-POVM Case estimator
    variance/bias conditions and the Raw 16-bit BF16 Class estimator bias condition. -/
def CaseHypotheses (p : CaseParams) : Prop :=
  (0 < p.deltaTrue ∧ 0 < p.v ∧ 0 < p.s ∧
   0 < p.qD ∧ 0 < p.qN ∧ p.qN ≤ p.qD ∧
   0 < p.cD ∧ 0 < p.cN ∧ p.cN < p.cD) ∧
  (p.pAEP < p.pAEM ∧ p.deltaU ≠ 0) ∧
  (p.hPlt 0 = 0 ∧ 0 < p.base ∧ 0 < p.cPG ∧ 0 < p.cOH) ∧
  (0 < p.DeltaR Omega.o11 ∧ p.DeltaR Omega.o11 < p.DeltaB Omega.o11) ∧
  (∀ x : Omega, inRest x → p.DeltaB x ≤ 0 → 0 < p.DeltaR x) ∧
  (p.caseVar ≤ p.rawVar ∧ p.caseBias = 0 ∧ 0 < p.rawBias)

/-- Conclusions of Theorems 1-5 plus E8 / 2E8 counts, VMK multiplicity and
    alpha scaling, and strict MSE dominance of the SO(d) + E8-POVM Case
    estimator over the unconditioned pooled Raw 16-bit BF16 Class estimator. -/
def CaseConclusions (p : CaseParams) : Prop :=
  (ratioLt (zPoolSqNum p.deltaTrue p.qN p.cN) (zPoolSqDen p.qD p.cD p.v p.s)
           (zCondSqNum p.deltaTrue) (zCondSqDen p.v) ∧
   0 < zPoolSqNum p.deltaTrue p.qN p.cN ∧
   0 < zPoolSqDen p.qD p.cD p.v p.s ∧
   0 < zCondSqNum p.deltaTrue ∧
   0 < zCondSqDen p.v) ∧
  (hrEq H1Cell ∧ hrEq L2Cell ∧ hrLt (poolCell L2Cell H1Cell)) ∧
  (vasShift 0 p.pAEM p.pAEP p.deltaU ≠ 0 ∧
   (0 < p.deltaU → 0 < vasShift 0 p.pAEM p.pAEP p.deltaU) ∧
   (p.deltaU < 0 → vasShift 0 p.pAEM p.pAEP p.deltaU < 0)) ∧
  (hEpistaxis p.hPlt p.base p.cPG p.cOH 0 p.pg p.oh p.uri =
     hMuc p.base p.cPG p.cOH p.pg p.oh p.uri ∧
   0 < hMuc p.base p.cPG p.cOH p.pg p.oh p.uri ∧
   (∀ pg2 : Nat, p.pg < pg2 →
      hEpistaxis p.hPlt p.base p.cPG p.cOH 0 p.pg p.oh p.uri <
      hEpistaxis p.hPlt p.base p.cPG p.cOH 0 pg2 p.oh p.uri) ∧
   (∀ oh2 : Nat, p.oh < oh2 →
      hEpistaxis p.hPlt p.base p.cPG p.cOH 0 p.pg p.oh p.uri <
      hEpistaxis p.hPlt p.base p.cPG p.cOH 0 p.pg oh2 p.uri)) ∧
  (omegaSplit ∧
   (¬ (∀ x : Omega, p.DeltaR x > max 0 (p.DeltaB x))) ∧
   (∀ S : Omega → Prop, (∀ x, S x → inRest x) →
      (∀ x, S x → p.DeltaB x ≤ 0) →
      (∀ x, S x → 0 < p.DeltaR x) →
      (∀ x, S x → p.DeltaR x > max 0 (p.DeltaB x) ∧ max 0 (p.DeltaB x) = 0))) ∧
  (e8Total = 256 ∧ e8Shell1POVM = 120 ∧ e8Shell2PVM = 135 ∧
   e8Shell1POVM + e8Shell2PVM + 1 = e8Total ∧
   (∀ d : Nat, vmkM d = 8 * d ∧ 0 < 2 ^ vmkM d ∧
      ratioEq (p.alphaNum * 2 ^ vmkM d) (vmkAlphaDen p.alphaDen d)
              p.alphaNum p.alphaDen) ∧
   mse p.caseVar p.caseBias < mse p.rawVar p.rawBias)

/-- Theorem 6: bridges Theorems 1-5 with the E8 / 2E8 (`1 + 120 + 135 = 256`)
    Venkov 7-design POVM/PVM and finitary von Mises-Kolmogorov (`m = 8d`,
    `alpha_d = 2^(-8d) * alpha`) collectivity falsification, proving strict
    SO(d) + E8-POVM Case MSE dominance over unconditioned pooled Raw 16-bit
    BF16 Class estimators. -/
def thm_bo021_vmk_e8_povm_clinical_case_bridge : Prop :=
  ∀ (p : CaseParams), CaseHypotheses p → CaseConclusions p
end StageM.BO021
