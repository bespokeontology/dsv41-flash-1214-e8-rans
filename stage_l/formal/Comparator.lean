/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Stage L (`CA-24`, `v2.4.0`) Lean 4 Dual-Environment Kernel Comparator (`Comparator.lean`):
  1. Verifies 10/10 shared definitions/propositions in `Challenge` and `Solution` have identical kernel ASTs.
  2. Verifies 4/4 Stage L theorems in `Solution` prove the exact `Challenge` `Prop_*` targets.
  3. Verifies 4/4 theorems depend strictly on `propext`, `Quot.sound`, `Classical.choice`.
  4. Verifies 0 forbidden escape tokens in `Solution.lean`.
  5. Runs independent Rust `nanoda_bin` replay (`leanexport` -> `nanoda_bin`) using `.lake/` scratch files.
-/

import Lean

open Lean

private def defNames : List Name := [
  `BespokeOntology.StageL.permMatrix,
  `BespokeOntology.StageL.bf16NormalValue,
  `BespokeOntology.StageL.fp16NormalValue,
  `BespokeOntology.StageL.factoredFp16Exponent,
  `BespokeOntology.StageL.specGreedyEmit,
  `BespokeOntology.StageL.specRadonNikodymMarginal,
  `BespokeOntology.StageL.Prop_CsrGroupedGemmAlgebraicEquivalence,
  `BespokeOntology.StageL.Prop_ExponentFactoredBf16ToFp16Lossless,
  `BespokeOntology.StageL.Prop_DoubleBufferedDmaNoAliasing,
  `BespokeOntology.StageL.Prop_SpecMGreedyAndKdlRadonNikodymExactness
]

private def thmTargets : List (Name × Name) := [
  (`BespokeOntology.StageL.thm_csr_grouped_gemm_algebraic_equivalence,
   `BespokeOntology.StageL.Prop_CsrGroupedGemmAlgebraicEquivalence),
  (`BespokeOntology.StageL.thm_exponent_factored_bf16_to_fp16_lossless,
   `BespokeOntology.StageL.Prop_ExponentFactoredBf16ToFp16Lossless),
  (`BespokeOntology.StageL.thm_double_buffered_dma_no_aliasing,
   `BespokeOntology.StageL.Prop_DoubleBufferedDmaNoAliasing),
  (`BespokeOntology.StageL.thm_spec_m_greedy_and_kdl_radon_nikodym_exactness,
   `BespokeOntology.StageL.Prop_SpecMGreedyAndKdlRadonNikodymExactness)
]

private def permittedAxioms : List Name := [
  `propext,
  `Quot.sound,
  `Classical.choice
]

private partial def collectAxiomsDfs (env : Environment) (n : Name)
    (visited : NameSet) (axioms : NameSet) (opaques : NameSet) : (NameSet × NameSet × NameSet) :=
  if visited.contains n then (visited, axioms, opaques)
  else
    let visited := visited.insert n
    match env.find? n with
    | none => (visited, axioms, opaques)
    | some (.axiomInfo _) => (visited, axioms.insert n, opaques)
    | some (.opaqueInfo oi) =>
      let deps := oi.type.getUsedConstants ++ oi.value.getUsedConstants
      deps.foldl (fun (v, a, o) d => collectAxiomsDfs env d v a o) (visited, axioms, opaques.insert n)
    | some (.thmInfo ti) =>
      let deps := ti.type.getUsedConstants ++ ti.value.getUsedConstants
      deps.foldl (fun (v, a, o) d => collectAxiomsDfs env d v a o) (visited, axioms, opaques)
    | some (.defnInfo di) =>
      let deps := di.type.getUsedConstants ++ di.value.getUsedConstants
      deps.foldl (fun (v, a, o) d => collectAxiomsDfs env d v a o) (visited, axioms, opaques)
    | some ci =>
      let deps := ci.type.getUsedConstants
      deps.foldl (fun (v, a, o) d => collectAxiomsDfs env d v a o) (visited, axioms, opaques)

private def collectAxiomsAndOpaquesFor (env : Environment) (n : Name) : (List Name × List Name) :=
  let (_, axs, ops) := collectAxiomsDfs env n {} {} {}
  (axs.toList, ops.toList)

private def checkNoForbiddenTokens (src : String) : List String :=
  let atExtern := String.singleton (Char.ofNat 64) ++ "[extern]"
  let forbidden := ["sorry", "admit", "native_decide", "implemented_by", "skipKernelTC", atExtern, "unsafe ", "axiom ", "partial "]
  forbidden.filter fun tok => (src.splitOn tok).length > 1

def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let mut nanodaBin : Option String := none
  let mut requireNanoda : Bool := false
  let mut leanExportBin : String := "leanexport"
  let mut solutionPath : String := "Solution.lean"
  let mut i := 0
  while i < args.length do
    match args[i]? with
    | some "--nanoda" =>
      nanodaBin := args[i + 1]?
      i := i + 2
    | some "--require-nanoda" =>
      requireNanoda := true
      i := i + 1
    | some "--leanexport" =>
      if let some p := args[i + 1]? then leanExportBin := p
      i := i + 2
    | some "--solution" =>
      if let some p := args[i + 1]? then solutionPath := p
      i := i + 2
    | _ =>
      i := i + 1

  let envChal ← importModules #[{ module := `Challenge }] {} (trustLevel := 0)
  let envSol  ← importModules #[{ module := `Solution  }] {} (trustLevel := 0)

  for dn in defNames do
    match envChal.find? dn, envSol.find? dn with
    | some ciC, some ciS =>
      if not (ciC.levelParams == ciS.levelParams && ciC.type == ciS.type) then
        IO.eprintln ("FAIL: definition signature mismatch for " ++ toString dn)
        return 1
      match ciC.value?, ciS.value? with
      | some vC, some vS =>
        if not (vC == vS) then
          IO.eprintln ("FAIL: definition body mismatch for " ++ toString dn)
          return 1
      | _, _ =>
        IO.eprintln ("FAIL: missing definition body for " ++ toString dn)
        return 1
    | _, _ =>
      IO.eprintln ("FAIL: definition " ++ toString dn ++ " missing from Challenge or Solution")
      return 1
  IO.println "[COMPARATOR] 10/10 shared definition/prop kernel ASTs identical (Challenge == Solution)"

  for (tn, pn) in thmTargets do
    match envSol.find? tn with
    | some ciS =>
      let expectedType := Expr.const pn []
      let ciP := envChal.find? pn
      let okType := (ciS.type == expectedType) ||
        (match ciP with
         | some pInfo => match pInfo.value? with | some pv => ciS.type == pv | none => false
         | none => false)
      if not okType then
        IO.eprintln ("FAIL: theorem " ++ toString tn ++ " type does not match " ++ toString pn)
        return 1
      let (axs, ops) := collectAxiomsAndOpaquesFor envSol tn
      let bad := axs.filter fun a => not (permittedAxioms.contains a)
      if not bad.isEmpty then
        IO.eprintln ("FAIL: theorem " ++ toString tn ++ " uses unpermitted axioms: " ++ toString bad)
        return 1
      let badOps := ops.filter fun o => o.getRoot == `BespokeOntology
      if not badOps.isEmpty then
        IO.eprintln ("FAIL: theorem " ++ toString tn ++ " depends on opaque/valueless constants: " ++ toString badOps)
        return 1
      IO.println ("[COMPARATOR] PASS theorem " ++ toString tn ++ " : " ++ toString pn ++ " | axioms=" ++ toString axs ++ " | local_opaques=0")
    | none =>
      IO.eprintln ("FAIL: theorem " ++ toString tn ++ " missing from Solution")
      return 1

  let solSrc ← IO.FS.readFile solutionPath
  let hits := checkNoForbiddenTokens solSrc
  if not hits.isEmpty then
    IO.eprintln ("FAIL: forbidden escape tokens in " ++ solutionPath ++ ": " ++ toString hits)
    return 1
  IO.println "[COMPARATOR] PASS Solution.lean escape audit (0 forbidden tokens)"

  if requireNanoda && nanodaBin.isNone then
    IO.eprintln "FAIL: --require-nanoda set without --nanoda <binary>"
    return 1

  if let some nbin := nanodaBin then
    IO.FS.createDirAll ".lake"
    let expFile := ".lake/stage_l_comparator.export"
    let cfgFile := ".lake/stage_l_comparator_nanoda.json"
    let leOut ← IO.Process.output {
      cmd := leanExportBin
      args := #["Solution", "--",
        "BespokeOntology.StageL.thm_csr_grouped_gemm_algebraic_equivalence",
        "BespokeOntology.StageL.thm_exponent_factored_bf16_to_fp16_lossless",
        "BespokeOntology.StageL.thm_double_buffered_dma_no_aliasing",
        "BespokeOntology.StageL.thm_spec_m_greedy_and_kdl_radon_nikodym_exactness"]
    }
    if not (leOut.exitCode == 0) then
      IO.eprintln ("FAIL: leanexport exited " ++ toString leOut.exitCode ++ ": " ++ leOut.stderr)
      return 1
    IO.FS.writeFile expFile leOut.stdout
    let cfgJson := "{\"export_file_path\":\"" ++ expFile ++ "\",\"use_stdin\":false,\"permitted_axioms\":[\"propext\",\"Quot.sound\",\"Classical.choice\"],\"unpermitted_axiom_hard_error\":true,\"enable_partitions\":false,\"nat_extension\":true,\"string_extension\":true,\"pp_decl_depth\":0,\"pp_options\":{},\"pp_to_stdout\":false,\"print_success_message\":true}\n"
    IO.FS.writeFile cfgFile cfgJson
    let nOut ← IO.Process.output { cmd := nbin, args := #[cfgFile] }
    if not (nOut.exitCode == 0) then
      IO.eprintln ("FAIL: nanoda_bin exited " ++ toString nOut.exitCode ++ ": " ++ nOut.stdout ++ " " ++ nOut.stderr)
      return 1
    IO.println "[COMPARATOR] PASS independent Rust nanoda_bin kernel verification (rc=0)"

  IO.println "[COMPARATOR] ALL_GATES_PASSED"
  return 0
