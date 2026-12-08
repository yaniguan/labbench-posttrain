/-
Trusted second-stage checker for Lean proof rewards (see `bioenvs/lean_check.py`).

It runs in a fresh process that never elaborates model-written code:
1. reads the candidate's compiled `.olean` data directly (the candidate module is NOT imported,
   so none of its code or initializers run);
2. imports only the candidate's declared imports (e.g. Mathlib, from the official cache);
3. re-sends every constant of the candidate module to the kernel (`Kernel.Environment.replay`),
   so constants added by meta code without a kernel check are re-checked;
4. reports the target's kind, a structural hash of its type, and every axiom it reaches;
5. parses the proof body with the imported grammar and requires it to be exactly one term.

Usage: `lean --run TrustedCheck.lean <file.olean> <target> <body.txt> [ns1,ns2,...]`; prints one JSON
line. The optional namespaces (from the context's `open`/`namespace` lines) activate scoped syntax
for the parse gate only.
-/
import Lean
open Lean

/-- Axioms reachable from `n` in a kernel environment. -/
partial def axiomsOf (env : Kernel.Environment) (n : Name) : Array Name := Id.run do
  let mut seen : NameSet := {}
  let mut todo : Array Name := #[n]
  let mut out : Array Name := #[]
  while h : todo.size > 0 do
    let c := todo.back
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    match env.find? c with
    | some ci =>
      if ci matches .axiomInfo _ then out := out.push c
      for d in ci.getUsedConstantsAsSet do todo := todo.push d
    | none => out := out.push (`__missing__ ++ c)
  return out

def jsonStr (s : String) : String := (Json.str s).compress

unsafe def main (args : List String) : IO UInt32 := do
  let (olean, target, body?, opens) ← match args with
    | [o, t, b] => pure (o, t, b, "")
    | [o, t, b, ns] => pure (o, t, b, ns)
    | _ => IO.println "{\"ok\":false,\"reason\":\"usage: olean target bodyfile [ns1,ns2]\"}"; return 2
  initSearchPath (← findSysroot)
  let base := ((System.FilePath.mk olean).withExtension "").toString
  let mut fnames : Array System.FilePath := #[olean]
  for ext in [".olean.server", ".olean.private"] do
    if ← System.FilePath.pathExists (base ++ ext) then fnames := fnames.push (base ++ ext)
  let parts ← readModuleDataParts fnames
  let some (mod, _) := parts.back? | IO.println "{\"ok\":false,\"reason\":\"no olean data\"}"; return 1
  enableInitializersExecution
  let mut env ← importModules mod.imports {} (loadExts := true)
  -- scoped notation opened by the context (`open Matrix` makes `Cᵀ` parse)
  for ns in opens.splitOn "," do
    if !ns.isEmpty then env := ScopedEnvExtension.activateScoped Parser.parserExtension env ns.toName
  -- parse gate: the body must be exactly one term
  let body ← IO.FS.readFile body?
  let parsed := match Parser.runParserCategory env `term body with
    | .ok _ => "true" | .error _ => "false"
  let mut newConsts : Std.HashMap Name ConstantInfo := {}
  for (n, ci) in mod.constNames.zip mod.constants do
    newConsts := newConsts.insert n ci
  let kenv ← try env.toKernelEnv.replay newConsts
    catch e =>
      IO.println s!"\{\"ok\":false,\"parsed\":{parsed},\"reason\":{jsonStr ("kernel replay failed: " ++ toString e)}}"
      return 1
  let tgt := target.toName
  let matches_ := mod.constNames.filter fun n => n == tgt || (privateToUserName? n) == some tgt
  let some name := matches_[0]? | IO.println s!"\{\"ok\":false,\"parsed\":{parsed},\"reason\":\"target not found\"}"; return 1
  let some ci := kenv.find? name | IO.println "{\"ok\":false,\"reason\":\"target missing after replay\"}"; return 1
  let isThm := ci matches .thmInfo _
  let axs := axiomsOf kenv name
  let axJson := ",".intercalate (axs.toList.map (jsonStr ∘ toString))
  IO.println s!"\{\"ok\":true,\"parsed\":{parsed},\"is_theorem\":{isThm},\"replayed\":{newConsts.size},\"type_hash\":\"{ci.type.hash}\",\"axioms\":[{axJson}]}"
  return 0
