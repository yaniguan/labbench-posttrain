# Lean proof-completion env (`lean_proof`)

A verifiable-reward environment where the reward comes from the Lean 4 kernel, not from a heuristic.
The tasks come from [google-deepmind/formal-papers](https://github.com/google-deepmind/formal-papers),
released Dec 4 2026.

## Source corpus (measured Dec 7 2026)

| item | value |
|---|---|
| hub repo `formal-papers` | PaperLib library: 84,018 `.lean` files, ~80M lines, 6.4 GB checked out; Lean `v4.36.0`, Mathlib `v4.36.0`, TauCeti, cslib |
| papers | in period repos `formal-papers-<period>`; one standalone Lake package per work, each with `formalization.yaml` (source license, axioms, `sorry_count`) |
| `formal-papers-2026` | 4,912 works, 2.8 GB checked out, `sorry_count` 0 in every `formalization.yaml` |
| Mathlib-only files (2026) | 1,943 files in 1,571 works (these need only Mathlib to check, not PaperLib) |
| tasks built (2026, reference proof <= 1,500 chars) | 104,019: train 83,805 (1,252 works), val 9,654 (162), test 10,560 (157) |
| license | formalizations Apache-2.0; source papers are permissively licensed (CC BY, CC0, ...), and each row keeps `source_license` |

Upstream warns that the formalizations were generated automatically and statements may diverge from the papers.
This env uses them only as Lean theorems with checked proofs, not as faithful renderings of the papers.
Megatheorems (PaperLib results backed by a private axiom) cannot appear, since tasks import only Mathlib.

Nothing from the corpus is committed. `scripts/build_lean_papers_data.py` fetches a period repo
(sparse, Lean files and metadata only) and writes `data/lean_papers/` (gitignored).

## Task

The policy sees the file context (imports and all earlier declarations of the same file) and the target
statement with its docstring. It returns only the proof body, i.e. what follows `:=`, in a fenced
lean block. The env inserts that body under the fixed statement. The policy never writes the statement.

Split is by work (sha256 of the work id: 80/10/10), so no paper appears in two splits.

## Reward: binary and fail-closed

1.0 only if every layer passes, otherwise 0.0.

| layer | where | what it closes |
|---|---|---|
| statement hash | Python | edited task rows (`statement_sha256` of the header) |
| token guard | Python | `sorry`, `admit`, `native_decide`, `ofReduceBool`, `set_option`, `run_tac`, `macro`/`elab`/`syntax`, `#exit`, `axiom`, new top-level commands, `attribute`, `open private`, `Lean.Elab`/`Lean.Meta`/`Environment`, ... (cheap first filter, not trusted) |
| compile | `lean -o` (elaborates model code) | errors, `declaration uses sorry`, `#exit` |
| kernel replay | `lean/TrustedCheck.lean`, separate process | reads the candidate `.olean` without importing it, re-sends every constant of the candidate module to the kernel (`Kernel.Environment.replay`) |
| axiom allowlist | trusted process | axioms reachable from the target must be a subset of {propext, Classical.choice, Quot.sound}; catches `sorryAx`, native_decide auxiliary axioms (`t._native.native_decide.ax_1_1`), axioms added by meta code |
| statement type | trusted process | target must be a theorem; its type hash must equal the hash recorded when the reference proof was verified (rows built with `--verify`) |
| parse gate | trusted process | the body must parse as exactly one term with the imported grammar (scoped syntax from the context's `open` lines is activated); closes `#exit`, `end`, extra declarations, string/comment injection |
| timeout | both processes | wall clock; scored 0 and logged as `timeout` |

The guard is a convenience; the trusted stage alone rejects every attack in the tests with the guard switched off.

### Why the second process is needed (reproduced in CI)

The body below adds `t.fake : False` with kernel checking switched off and uses it to prove `False`:

```lean
by
  run_tac do
    Lean.withOptions (fun o => o.setBool `debug.skipKernelTC true) <|
      Lean.addDecl (.thmDecl { name := `t.fake, levelParams := [], type := Lean.mkConst ``False,
                               value := Lean.mkConst ``True.intro })
  exact t.fake
```

On Lean 4.36.0, `lean` exits 0 and `#print axioms t` prints `'t' does not depend on any axioms`.
A checker that only compiles the file and reads `#print axioms` accepts a proof of `False`.
The kernel-replay stage rejects it ("declaration type mismatch, 't.fake' has type True but it is expected
to have type False"). See `test_real_unchecked_declaration_needs_kernel_replay`.

### No partial credit

"Fraction of goals closed" can be gamed by splitting the goal and closing the easy parts.
"Fewer errors" teaches short, empty proofs (the same failure as the empty-argument hack in the protocol IR reward).
Components (`compiled`, `axioms_ok`, `guard_ok`, `timeout`, `copied_reference`, `check_seconds`)
are logged and exposed as GDPO channels, but never added into the reward.
Use the usual control arms (`reward_mode=format|random|incorrect`). If the format arm gains, the checker leaks.

## Measured on the box (Mathlib v4.36.0 cache, 8 vCPU shared with other jobs)

Times are per proof and include both processes (compile, then trusted replay). The box was shared with
other jobs (load average 5-17 on 8 vCPU), so treat them as upper bounds.

**Reference proofs through the full two-stage checker** (`build_lean_papers_data.py --verify 50`, 50 random
tasks per split from `formal-papers-2026`):

| split | checked | accepted | compiled | median s | mean s |
|---|---:|---:|---:|---:|---:|
| train | 50 | 49 | 50 | 20.1 | 27.9 |
| val | 50 | 50 | 50 | 9.7 | 14.6 |
| test | 50 | 50 | 50 | 9.4 | 10.3 |
| total | 150 | 149 (99.3%) | 150 | | |

The one rejection compiled but the trusted stage returned no output (likely starved during the most heavily
loaded stretch; not investigated). It is scored 0, which is the fail-closed outcome.
Earlier verification passes found four builder or checker bugs, all fixed before the run above:
- namespaces closed by `public section ... end` were tracked wrongly;
- a `let ... :=` inside a statement was taken as the proof separator;
- scoped notation (`Cᵀ` after `open Matrix`) failed the parse gate;
- the corpus option `maxSynthPendingDepth=3` was missing, so one context did not elaborate.

**One-line automation baselines (reward floor)** (`lean_proof_baselines.py --split test --n 30`):

| body | proves |
|---|---:|
| reference proof | 30/30 |
| `by rfl` | 7/30 |
| `by aesop` | 6/30 |
| `by exact?` | 6/30 |
| `by decide` | 2/30 |
| `by simp`, `by omega`, `by norm_num` | 0/30 each |
| any of the above | 9/30 |

So about 30% of tasks are already solved by a single tactic; filter them out before RL. That leaves 21/30
items that are verified and not trivially closed. Median time for a failing one-line attempt is 3.5-4.7 s
(9.4 s for `exact?`).

**Attacks** (`tests/test_lean_proof_env.py`; the real-Lean tests run in CI against core Lean 4.36.0):
- **Guard layer:** 18 attack bodies, all rejected by the guard. 9 ordinary proof styles, all allowed.
- **Guard off:** 5 bodies, all rejected by the compile and trusted stages: `sorry`, `#exit`, an extra theorem, `native_decide`, and an ill-typed term.
- **Kernel replay required:** the unchecked-declaration attack below is accepted by a compile-plus-`#print axioms` checker and rejected by kernel replay.
- **Fail-closed logic:** unit tests with a scripted backend cover missing or duplicate axiom reports, replay failure, the parse gate, the theorem kind and a changed type hash.

## Usage

```bash
# 1. Lean + Mathlib cache in any Lake project pinned to v4.36.0 (about 7.4 GB; put it on scratch disk)
mkdir -p /scratch/leanchk && cd /scratch/leanchk
printf 'name = "leanchk"\n[[require]]\nname = "mathlib"\ngit = "https://github.com/leanprover-community/mathlib4"\nrev = "v4.36.0"\n' > lakefile.toml
echo 'leanprover/lean4:v4.36.0' > lean-toolchain
lake update mathlib && lake exe cache get

# 2. Build tasks (and verify N reference proofs per split; -1 = all, which also records type hashes)
LEAN_CHECK_PROJECT=/scratch/leanchk python scripts/build_lean_papers_data.py --fetch 2026 \
    --out data/lean_papers --verify 50 --workers 8

# 3. Difficulty filter / reward floor
LEAN_CHECK_PROJECT=/scratch/leanchk python scripts/lean_proof_baselines.py --split val --n 200 --workers 8

# 4. Env
python -c "from bioenvs import make_env; e = make_env('lean_proof', split='train', verified_only=True); print(e.reset()[:500])"
```

`LEAN_CHECK_CMD='["ssh","host","cd proj && lake env lean --stdin"]'` selects a compile-only remote backend.
It has no kernel-replay stage, so use it for evaluation only, not for RL.

## Limits

- Only Mathlib-only files are used; tasks that need PaperLib would need its build cache, which is far larger than Mathlib's.
- No memory cgroup: a memory bomb is bounded only by the wall-clock timeout. On a cluster, run the checker under a cgroup or `ulimit`.
- Type hashes exist only for rows verified with `--verify`. For other rows the statement is still fixed by construction and kernel-replayed, but not hash-compared; train with `verified_only=True`.
- Contamination: proofs are new as of Dec 4 2026, so only base models with an earlier cutoff are clean. Record the checkpoint date.
- The trusted stage runs `lean --run` (interpreted). Set `LEAN_TRUSTED_CHECK_EXE` to a compiled binary of `TrustedCheck.lean` to save a few seconds per check.

## How it fits the auto-lab reward design

This is the strongest form of the "verifier-based" reward from `reward_design`: the environment owns the spec, the policy writes only the body,
and a separate process re-derives the verdict. The same structure carries over to the protocol IR rewards:
1. Fix the spec header in the env.
2. Let the model emit only the IR body.
3. Re-check it in a fresh process (LabLean-style validity checker).
4. Make the checker emit a ledger of what it did not check (defaults filled, empty arguments, unknown ops). That ledger plays the role of `sorryAx`: reward 1 only if it is empty or on an allowlist.

The `formalization.yaml` axiom list and the `@[megatheorem]` convention suggest a per-protocol assumption ledger (device limits and physical facts stated as tagged assumptions), so every verdict says exactly which unproved assumptions it relied on.

## Related work (pointers)

Lean RL provers (DeepSeek-Prover, Kimina-Prover, Goedel-Prover) use compile-based rewards on miniF2F, ProofNet and Lean Workbook;
lean4checker, SafeVerify and leanprover/comparator are kernel-replay / statement-comparison checkers of the kind added here.
This corpus differs from those benchmarks: it holds research-level, paper-specific lemmas released after common model cutoffs, with paper-level grouping that supports leakage-free splits.
