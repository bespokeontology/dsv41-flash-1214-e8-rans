/-
SPDX-License-Identifier: Apache-2.0
Copyright 2026 The Passive Quantum Memory Authors
Copyright 2026 bespoke ontology (the kitchen)

Wave 14 (`BO-OPEN-019` / `CA-23`) Lean 4 Dual-Environment Kernel Comparator (`Comparator.lean`):
  1. Verifies 6/6 shared definitions/propositions in `Challenge` and `Solution` have identical kernel ASTs.
  2. Verifies 4/4 Wave 14 theorems in `Solution` prove the exact `Challenge` `Prop_*` targets.
  3. Verifies 4/4 theorems depend strictly on `propext`, `Quot.sound`, `Classical.choice`.
  4. Verifies 0 forbidden escape tokens in `Solution.lean`.
  5. Runs independent Rust `nanoda_bin` replay (`leanexport` -> `nanoda_bin`) using `.lake/` scratch files.
-/

import Lean

open Lean

private def defNames : List Name := [
  `BespokeOntology.Wave14.BiopharmaMetrology.mixtureVariance,
  `BespokeOntology.Wave14.BiopharmaMetrology.withinEndotypeVariance,
  `BespokeOntology.Wave14.BiopharmaMetrology.Prop_MixtureVarianceInflation,
  `BespokeOntology.Wave14.BiopharmaMetrology.Prop_ConditionedSNRRescue,
  `BespokeOntology.Wave14.BiopharmaMetrology.Prop_RotationalOperatorNonCommutativity,
  `BespokeOntology.Wave14.BiopharmaMetrology.Prop_TregSparingOrthogonality
]

private def thmTargets : List (Name × Name) := [
  (`BespokeOntology.Wave14.BiopharmaMetrology.thm_mixture_variance_inflation,
   `BespokeOntology.Wave14.BiopharmaMetrology.Prop_MixtureVarianceInflation),
  (`BespokeOntology.Wave14.BiopharmaMetrology.thm_conditioned_snr_rescue,
   `BespokeOntology.Wave14.BiopharmaMetrology.Prop_ConditionedSNRRescue),
  (`BespokeOntology.Wave14.BiopharmaMetrology.thm_rotational_operator_noncommutativity,
   `BespokeOntology.Wave14.BiopharmaMetrology.Prop_RotationalOperatorNonCommutativity),
  (`BespokeOntology.Wave14.BiopharmaMetrology.thm_treg_sparing_orthogonality,
   `BespokeOntology.Wave14.BiopharmaMetrology.Prop_TregSparingOrthogonality)
]

private def permittedAxioms : List Name := [
  `propext,
  `Quot.sound,
  `Classical.choice
]

private partial def collectAxiomsDfs (env : Environment) (n : Name)
    (visited : NameSet) (axioms : NameSet) : (NameSet × NameSet) :=
  if visited.contains n then (visited, axioms)
  else
    let visited := visited.insert n
    match env.find? n with
    | none => (visited, axioms)
    | some (.axiomInfo _) => (visited, axioms.insert n)
    | some ci =>
      let deps := ci.type.getUsedConstants ++
        (match ci.value? with | some v => v.getUsedConstants | none => #[])
      deps.foldl (fun (v, a) d => collectAxiomsDfs env d v a) (visited, axioms)

private def collectAxiomsFor (env : Environment) (n : Name) : List Name :=
  (collectAxiomsDfs env n {} {}).2.toList

private def checkNoForbiddenTokens (src : String) : List String :=
  let forbidden := ["sorry", "admit", "native_decide", "implemented_by", "skipKernelTC", "@[extern]", "unsafe ", "axiom ", "partial "]
  forbidden.filter fun tok => (src.splitOn tok).length > 1

def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let mut nanodaBin : Option String := none
  let mut leanExportBin : String := "leanexport"
  let mut solutionPath : String := "Solution.lean"
  let mut i := 0
  while i < args.length do
    match args[i]? with
    | some "--nanoda" =>
      nanodaBin := args[i + 1]?
      i := i + 2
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
      if ciC.levelParams != ciS.levelParams || ciC.type != ciS.type then
        IO.eprintln s!"FAIL: definition signature mismatch for {dn}"
        return 1
      match ciC.value?, ciS.value? with
      | some vC, some vS =>
        if vC != vS then
          IO.eprintln s!"FAIL: definition body mismatch for {dn}"
          return 1
      | _, _ =>
        IO.eprintln s!"FAIL: missing definition body for {dn}"
        return 1
    | _, _ =>
      IO.eprintln s!"FAIL: definition {dn} missing from Challenge or Solution"
      return 1
  IO.println "[COMPARATOR] 6/6 shared definition/prop kernel ASTs identical (Challenge == Solution)"

  for (tn, pn) in thmTargets do
    match envSol.find? tn with
    | some ciS =>
      let expectedType := Expr.const pn []
      let ciP := envChal.find? pn
      let okType := (ciS.type == expectedType) ||
        (match ciP with
         | some pInfo => match pInfo.value? with | some pv => ciS.type == pv | none => false
         | none => false)
      if !okType then
        IO.eprintln s!"FAIL: theorem {tn} type does not match {pn}"
        return 1
      let axs := collectAxiomsFor envSol tn
      let bad := axs.filter fun a => !(permittedAxioms.contains a)
      if !bad.isEmpty then
        IO.eprintln s!"FAIL: theorem {tn} uses unpermitted axioms: {bad}"
        return 1
      IO.println s!"[COMPARATOR] PASS theorem {tn} : {pn} | axioms={axs}"
    | none =>
      IO.eprintln s!"FAIL: theorem {tn} missing from Solution"
      return 1

  let solSrc ← IO.FS.readFile solutionPath
  let hits := checkNoForbiddenTokens solSrc
  if !hits.isEmpty then
    IO.eprintln s!"FAIL: forbidden escape tokens in {solutionPath}: {hits}"
    return 1
  IO.println "[COMPARATOR] PASS Solution.lean escape audit (0 forbidden tokens)"

  if let some nbin := nanodaBin then
    IO.FS.createDirAll ".lake"
    let expFile := ".lake/wave14_comparator.export"
    let cfgFile := ".lake/wave14_comparator_nanoda.json"
    let leOut ← IO.Process.output {
      cmd := leanExportBin
      args := #["Solution", "--",
        "BespokeOntology.Wave14.BiopharmaMetrology.thm_mixture_variance_inflation",
        "BespokeOntology.Wave14.BiopharmaMetrology.thm_conditioned_snr_rescue",
        "BespokeOntology.Wave14.BiopharmaMetrology.thm_rotational_operator_noncommutativity",
        "BespokeOntology.Wave14.BiopharmaMetrology.thm_treg_sparing_orthogonality"]
    }
    if leOut.exitCode != 0 then
      IO.eprintln s!"FAIL: leanexport exited {leOut.exitCode}: {leOut.stderr}"
      return 1
    IO.FS.writeFile expFile leOut.stdout
    let cfgJson := "{\"export_file_path\":\"" ++ expFile ++ "\",\"use_stdin\":false,\"permitted_axioms\":[\"propext\",\"Quot.sound\",\"Classical.choice\"],\"unpermitted_axiom_hard_error\":true,\"enable_partitions\":false,\"nat_extension\":true,\"string_extension\":true,\"pp_decl_depth\":0,\"pp_options\":{},\"pp_to_stdout\":false,\"print_success_message\":true}\n"
    IO.FS.writeFile cfgFile cfgJson
    let nOut ← IO.Process.output { cmd := nbin, args := #[cfgFile] }
    if nOut.exitCode != 0 then
      IO.eprintln s!"FAIL: nanoda_bin exited {nOut.exitCode}: {nOut.stdout} {nOut.stderr}"
      return 1
    IO.println "[COMPARATOR] PASS independent Rust nanoda_bin kernel verification (rc=0)"

  IO.println "[COMPARATOR] ALL_GATES_PASSED"
  return 0
