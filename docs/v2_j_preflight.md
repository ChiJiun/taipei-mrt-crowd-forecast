# J preflight and result-contract handoff

This is an unlocked technical draft for Issue #20. It reads only August validation handoffs and synthetic fixtures. It neither authorizes September access nor substitutes for `results/v2/locked_manifest.json`.

## Current handoff status

| Workflow | Architecture / model IDs | Evidence checked now | Still required before lock |
|---|---|---|---|
| G | LightGBM `history-only`, `G0a`, `G0b` | Tracked metadata plus 12 read-only gitignored fitted artifacts in the G worktree; full budget/stop records | G1–G5; G7/no-combination decision; day-type WAPE/MASE not already computed |
| H1 | GRU `H0`; TCN `H1`; STGCN `H2` Identity, `H3` Physical, `H4` OD | Read-only r1 temporal/STGCN handoffs, 15 checkpoints/predictions/scores/curves/run records and graphs | Formal r2 handoff and freeze decision |
| H2 workflow | Graph WaveNet `H6` fixed OD, `H7` Adaptive | `j_handoff.json`, six `best.pt` files, graph/support artifacts and run records | Preserve all null/negative graph findings after lock |
| I | Dashboard / offline delivery | Existing v1/demo work is outside this preflight | Issue #36 v2 ingestion contract and offline acceptance evidence |

The label “H2” is overloaded. `workflow=H1, model_id=H2, architecture=STGCN, graph=identity` means the STGCN Identity control. `workflow=H2, architecture=Graph WaveNet` means the Graph WaveNet workstream.

G0 exposes a material limitation rather than hiding it: 11 of 12 fitted task artifacts reached the predeclared 3,000-round cap and their convergence remains unverified. Current H1 r1 and H2 runs likewise reached their 20-epoch cap. The executable result contract requires every row to retain this budget and stop disclosure.

## Re-run the sealed preflight

From the J checkout:

```powershell
$env:PYTHONPATH = "src"
python -B -m v2.j_preflight `
  --root . `
  --g-worktree <path-to-G-worktree> `
  --h1-worktree <path-to-H1-worktree> `
  --output results/v2/preflight/j-preflight-2026-12-12.json
```

The command reads upstream worktrees in place. Use `--fixed-time <ISO-8601>` to reproduce the timestamp. `checkout_provenance.J` records the commit that generated the evidence. A subsequent evidence-only commit has a different HEAD. `--require-complete` returns 2 while an upstream or final-entry integration item is pending. Failed validation returns 1.

If `results/v2/locked_manifest.json` exists, preflight stops before `_verify_g`, `_verify_h1`, or `_verify_h2` reads any handoff. Preflight output is confined to `results/v2/preflight/*.json`; it cannot target the manifest or `results/v2/final`.

G records a raw Parquet file hash for its cohort; H1/H2 record the ordered evaluation-key CSV. J reconstructs `station_id, origin_ts, target_ts, horizon, direction` from G and checks explicit LF and CRLF serializations. The matching serialization, panel SHA and checkout/training Git provenance are retained.

## Executable unified result table

`src/v2/j_results.py` validates normalized per-seed rows before aggregation:

- one exact panel SHA and ordered cohort-key SHA across G0, H1 and H2;
- validation stage/split, registered model identity, exact seed sets and four tasks per seed/subset;
- fixed sample counts of 69,972 for entries and 63,504 for exits for each horizon;
- finite MAE/RMSE/WAPE/MASE, actual checkpoint/config hashes and 40-character training Git SHA;
- max, actual and best training budget, cap flag, stop reason and convergence status.

It then creates per-task and four-task equal-weight macro rows. Each reports MAE/WAPE/MASE mean and sample SD plus `n_seeds`. G's single-seed SD is explicitly `not_applicable_single_seed`, never zero. The G0 day-type file currently supplies subset MAE/paired CI but not subset WAPE/MASE; those missing values remain a lock-blocking pending item rather than being fabricated.

## Scope and language for report and slides

| Scope | Count | Meaning |
|---|---:|---|
| v1-compatible | 122 | Original station names and historical v1 evaluation; comparison-only |
| v2-masked | 122 | Original names with the fixed direction mask; primary comparison |
| Physical network | 118 | Verified physical nodes; supplementary network/dashboard scope |
| Station-type K-means subset | 108 | Existing five-cluster subset; not a network-node count |

Link Load is an estimated load obtained by applying a fixed assignment to actual or predicted station entries. It is not observed section load or station-transfer load accuracy. Keep v1 sources and later v2 analysis separate.

Do not hide failed or non-improving G features, a GNN that does not beat LightGBM, weak graph agreement, capped training, omitted experiments or incomplete handoffs. When discussing Issues #30, #31 or #37, cite the committed v1 artifact and source commit explicitly.

## Fail-closed final entry and 12/18 sequence

The future final runner must call the pre-open gate before it loads any September panel. All conditions are mandatory:

1. Commit the manifest at `results/v2/locked_manifest.json` with `locked: true` and the SHA of the already-frozen program commit in `git_sha`.
2. The J worktree is clean and the manifest records `git_dirty: false`. The frozen program commit is an ancestor of HEAD. The committed manifest is the sole tree difference between them.
3. Every declared panel, cohort, serialized cohort-key, evaluation config, output schema, model, config and graph file matches its manifest SHA. Run artifact, config and graph hashes must be covered by `hash_targets`. The nonempty `required_comparisons` list covers the frozen registry and the runs cover each comparison's registered seeds.
4. `results/v2/final` is absent or empty, with no prior output in the checked-out Git history. Corrections require a separately recorded reason and re-evaluation scope. A deleted, never-committed output leaves no Git history.

The gate is tested with real temporary Git repositories and synthetic input files. Integration with the September runner and completion of its frozen registry remain pending, so `--require-complete` returns 2.

On 12/18: integrate final G/H1/I/#27 handoffs; rerun with `--require-complete`; resolve all failures and pending items; review a manifest draft outside the reserved path; create the formal manifest once; then run every predeclared comparison and seed exactly once. Fill report/dashboard tables only from traced outputs and rerun strict cross-artifact number checks.
