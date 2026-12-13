# J preflight and result-contract handoff

This is an unlocked technical draft for Issue #20. It reads only August validation handoffs and synthetic fixtures. It neither authorizes September access nor substitutes for `results/v2/locked_manifest.json`.

## Current handoff status

| Workflow | Architecture / model IDs | Evidence checked now | Still required before lock |
|---|---|---|---|
| G | LightGBM `history-only`, `G0a`, `G0b`, G1–G5 | 12 G0 artifacts, G0 day types rescored, #42's 36 task scores and 52 paired intervals checked | Bundle the G runtime files and freeze the comparison registry. G nominates the existing G5 as G7. |
| H1 | GRU `H0`; TCN `H1`; STGCN `H2` Identity, `H3` Physical, `H4` OD | r2 supplies 15 runs with epoch budget, settings, checkpoints, predictions, scores, curves and graph checks. r1 remains a historical budget diagnostic. | Bundle r2 and freeze the comparison registry |
| H2 workflow | Graph WaveNet `H6` fixed OD, `H7` Adaptive | r2 `j_handoff.json` and `review.json`: six `best.pt` files, run records, curves, scores, graph/support artifacts and per-run epoch budget. r1 remains a historical budget diagnostic. | Preserve all null/negative graph findings after lock |
| I | Dashboard / offline delivery | Existing v1/demo work is outside this preflight | Issue #36 v2 ingestion contract and offline acceptance evidence |

The label “H2” is overloaded. `workflow=H1, model_id=H2, architecture=STGCN, graph=identity` means the STGCN Identity control. `workflow=H2, architecture=Graph WaveNet` means the Graph WaveNet workstream.

G0 reached the 3,000-round cap in 11 of 12 fitted task artifacts. H1 r2 reached its validation patience in all 15 runs, and H2 r2 in all 6. H1 r1 and H2 r1 reached the 20-epoch cap. Each task row retains its training budget and stop disclosure.

## Re-run the sealed preflight

From the J checkout:

```powershell
$env:PYTHONPATH = "src"
python -B -m v2.j_preflight `
  --root . `
  --g-worktree <path-to-G-worktree> `
  --h1-worktree <path-to-H1-worktree> `
  --output results/v2/preflight/j-preflight-august.json
```

Use the committed G and H1 source checkouts. Preflight reads them in place and excludes a source with tracked changes or non-ignored untracked files from the main table. Use `--fixed-time <ISO-8601>` to reproduce the timestamp; `generated_at` then records that given value rather than the time of the run, so committed evidence is generated without it. `checkout_provenance.J` records the commit that generated the evidence. A subsequent evidence-only commit has a different HEAD. `--require-complete` returns 2 while an upstream or final-entry item is pending. Failed validation returns 1 and records the failed handoff or missing file in the JSON evidence.

If `results/v2/locked_manifest.json` exists, preflight stops before `_verify_g`, `_verify_h1`, or `_verify_h2` reads any handoff. Preflight output is confined to `results/v2/preflight/*.json`; it cannot target the manifest or `results/v2/final`.

J uses the F-3 `build_regression_cohort` order and the five columns `station_id, origin_ts, target_ts, horizon, direction` serialized as UTF-8 CSV with header and LF, including the final LF. Timestamps are timezone-naive, formatted as `YYYY-MM-DD HH:MM:SS`. The original ordered LF digest is `8a470f09…`. The same cohort yields ordered CRLF `6223afb2…` (H1 and H2) and sorted LF `41c97617…` (H1 r2). The report keeps these separately from G's Parquet file digest and all training SHAs.

## Executable unified result table

`src/v2/j_results.py` validates normalized per-seed rows before aggregation:

- one exact panel SHA and ordered cohort-key SHA across G0, H1 and H2;
- validation stage/split, registered model identity, exact seed sets and four tasks per seed/subset;
- fixed sample counts of 69,972 for entries and 63,504 for exits for each horizon;
- finite MAE/RMSE/WAPE/MASE, actual checkpoint/config hashes and 40-character training Git SHA;
- max, actual and best training budget, cap flag, stop reason and convergence status.

It then creates per-task and four-task equal-weight macro rows with MAE/WAPE/MASE mean and sample SD plus `n_seeds`. Single-seed SD is `not_applicable_single_seed`. G0's day-type rows are recomputed from the original August predictions using the fixed F-3 mask, target-day classification and training-only MASE scales. Counts and MAE are cross-checked against the paired table. G extensions are rescored from the lossless August Parquet and deduplicated against G0b. The paired CI table is checked against its recorded SHA, complete comparison matrix, score deltas and reporting fields.

## Portable artifact bundle before freeze

J owns the runtime bundle under the existing ignored path `data/interim/v2/j-frozen/`. Keep each source's relative paths under a workflow directory, for example `data/interim/v2/j-frozen/G/data/interim/v2/formal/…`. The bundle is pending in this preflight.

| Source | Files to stage for runtime or August reproducibility |
|---|---|
| G | The 12 G0 and 32 extension task checkpoints, both settings files, G's training-time OD/SVD and feature-fitting provenance, the shared August cohort, and G0a/G0b predictions for day-type replay. G's committed lossless August evidence covers extension rescoring. |
| H1 | The 15 r2 `best.pt` files, the three STGCN graph matrices and descriptions, and the exact r2 settings from the training commit. Preserve the 15 ignored August prediction files for independent replay. |
| H2 | The six `best.pt` files, graph adjacency/diffusion supports, and trained settings. The current J base contains the committed model/support files. Any separate August replay export belongs in the evidence bundle once its checksum is available. |

Record each file's source commit, relative path, byte SHA-256 and destination. Check the source against the handoff first. Copy in binary form and compare destination and source SHA-256 with `Get-FileHash -Algorithm SHA256 -LiteralPath <file>`. When a source publishes an LF-normalized text checksum, verify that upstream checksum separately and record the actual byte SHA-256 for J. Keep the inventory alongside the lock draft for review. Verify each final `hash_targets` path is relative to the J checkout and points to the actual staged file. Confirm `git check-ignore` on private bundle paths and `git status --porcelain --untracked-files=all` on the J checkout. Include only the frozen runtime inputs in the final runner's hash targets. August replay data stays with the provenance inventory.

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

On 12/18, review the comparison registry, I and the alert thresholds, stage and rehash the portable bundle, and rerun preflight with `--require-complete`. After resolving the pending checks, review a manifest draft outside the reserved path and commit the formal manifest once. Run each frozen comparison and seed once, then verify report and dashboard numbers against the resulting artifacts.
