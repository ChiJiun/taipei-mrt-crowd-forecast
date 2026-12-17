# J preflight and result-contract handoff

> **Correction r2 (2026-12-17).** Attempt `j-v2-september-2026` stopped before the panel was opened because the `-m` entry minted its read permit from a duplicate module. The run id, journal, staging directory and reservation branch below are now `j-v2-september-2026-r2`; the r1 branch and journal are kept. See [docs/v2_j_correction_r2.md](v2_j_correction_r2.md).

This is an unlocked technical draft for Issue #20. It reads only August validation handoffs and synthetic fixtures. It neither authorizes September access nor substitutes for `results/v2/locked_manifest.json`.

## Current handoff status

| Workflow | Architecture / model IDs | Evidence checked now | Still required before lock |
|---|---|---|---|
| G | LightGBM `history-only`, `G0a`, `G0b`, G1–G5 | 12 G0 artifacts, G0 day types rescored, #42's 36 task scores and 52 paired intervals checked | Bundle the G runtime files and freeze the comparison registry. G nominates the existing G5 as G7. |
| H1 | GRU `H0`; TCN `H1`; STGCN `H2` Identity, `H3` Physical, `H4` OD | r2 supplies 15 runs with epoch budget, settings, checkpoints, predictions, scores, curves and graph checks. r1 remains a historical budget diagnostic. | Bundle r2 and freeze the comparison registry |
| H2 workflow | Graph WaveNet `H6` fixed OD, `H7` Adaptive | r2 `j_handoff.json` and `review.json`: six `best.pt` files, run records, curves, scores, graph/support artifacts and per-run epoch budget. r1 remains a historical budget diagnostic. | Preserve all null/negative graph findings after lock |
| I | Dashboard / offline delivery | Issue #36 receipt validates inherited desktop/mobile offline behavior and synthetic import against the audited Git blobs | Verify final export ingestion when the sealed run has been published |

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
  --draft data/interim/v2/j-frozen/manifest-draft.json `
  --verify-entry --replay-august --require-complete `
  --output results/v2/preflight/j-preflight-august.json
```

Stage the draft first from a clean J commit: `python -B -m v2.j_bundle ...`, then `python -B -m v2.j_alerts --root . --attach-draft`. The draft records that commit as both `git_sha` and `program_git_sha`, and records `origin_url`, the shared origin without credentials. Preflight's `j.artifact_bundle` requires `program_git_sha` to equal `git_sha` in the draft and `origin_url` to name the same repository as this checkout's origin. Preflight reads the I #36 receipt from `results/v2/evidence/i-issue-36-acceptance.json` by default; `--i-evidence <path>` overrides it, and the evidence then records the path as external. Use the committed G and H1 source checkouts. Preflight reads them in place and excludes a source with tracked changes or non-ignored untracked files from the main table. Use `--fixed-time <ISO-8601>` to reproduce the timestamp; `generated_at` then records that given value rather than the time of the run, so committed evidence is generated without it. `checkout_provenance.J` records the commit that generated the evidence. A subsequent evidence-only commit has a different HEAD. `--require-complete` returns 2 while an upstream or final-entry item is pending. Failed validation returns 1 and records the failed handoff or missing file in the JSON evidence.

If `results/v2/locked_manifest.json` exists, preflight stops before `_verify_g`, `_verify_h1`, or `_verify_h2` reads any handoff. Preflight output is confined to `results/v2/preflight/*.json`; it cannot target the manifest or `results/v2/final`.

J uses the F-3 `build_regression_cohort` order and the five columns `station_id, origin_ts, target_ts, horizon, direction` serialized as UTF-8 CSV with header and LF, including the final LF. Timestamps are timezone-naive, formatted as `YYYY-MM-DD HH:MM:SS`. The original ordered LF digest is `8a470f09…`. The same cohort yields ordered CRLF `6223afb2…` (H1 and H2) and sorted LF `41c97617…` (H1 r2). The report keeps these separately from G's Parquet file digest and all training SHAs.

## Committed I #36 receipt

`results/v2/evidence/i-issue-36-acceptance.json` is a byte-identical copy of the original receipt that I handed off (schema `taipei-mrt.i-issue-36-acceptance.v1`, as of 2026-12-14). Its SHA-256 `f2e48770da45795d10ebe9a6eda2c0a3734ca65df7654bcb5b6fa33d5595cb07` equals `I_SHA256` in `src/v2/j_readiness.py`. The original contains no local absolute paths, so it was committed unchanged. `.gitattributes` marks `results/v2/evidence/**` as `-text`, so a Windows checkout with `core.autocrlf=true` keeps the LF bytes and the pinned SHA. The receipt is a pre-acceptance: offline desktop/mobile behavior is inherited from the reviewed dashboard blobs, and the synthetic import passed. Formal ingestion of the September export (`j_import.status = awaiting_locked_exports`) is accepted separately after the run.

Preflight also checks `j.calendar_keys_august`: keys built only from the calendar and the fixed F-3 mask, the same way the bundle builds the September keys, must reproduce the real August cohort in order (266,952 rows, ordered LF `8a470f09…`). `final.entry.manifest_locked`, `clean_checkout`, `hash_targets` and `empty_output` pass on synthetic temporary Git repositories (`basis: synthetic_temporary_git_repositories`; `run` counts every case in `tests/v2/test_j_final.py`). `final.entry.integration` is an August replay of the unlocked draft. None of them exercises the real lock.

There is no separate continuity check on the September panel before the read, for three reasons. First, the panel is continuous by construction: `src/02_build_panel.py:54-58` reindexes every kept station onto the complete hourly grid from the first day of the start month to the last hour of the end month, with `reindex(fill_value=0)`, so no station-hour can be missing. Second, the lock gate pins `panel_sha256` over the whole file before the reader runs, so a panel that was altered later cannot be opened. Third, after the read the entry checks the ordered September key hash against the frozen keys, and `j.calendar_keys_august` shows that keys built from the calendar and the mask match the real August panel. A pre-read check on `ts` and `station` would have to open the guarded file outside F's reader and would add no protection beyond these.

## Executable unified result table

`src/v2/j_results.py` validates normalized per-seed rows before aggregation:

- one exact panel SHA and ordered cohort-key SHA across G0, H1 and H2;
- validation stage/split, registered model identity, exact seed sets and four tasks per seed/subset;
- fixed sample counts of 69,972 for entries and 63,504 for exits for each horizon;
- finite MAE/RMSE/WAPE/MASE, actual checkpoint/config hashes and 40-character training Git SHA;
- max, actual and best training budget, cap flag, stop reason and convergence status.

It then creates per-task and four-task equal-weight macro rows with MAE/WAPE/MASE mean and sample SD plus `n_seeds`. Single-seed SD is `not_applicable_single_seed`. G0's day-type rows are recomputed from the original August predictions using the fixed F-3 mask, target-day classification and training-only MASE scales. Counts and MAE are cross-checked against the paired table. G extensions are rescored from the lossless August Parquet and deduplicated against G0b. The paired CI table is checked against its recorded SHA, complete comparison matrix, score deltas and reporting fields.

## Portable artifact bundle before freeze

J owns the runtime bundle under the ignored path `data/interim/v2/j-frozen/`. `python -B -m v2.j_bundle --root . --g-worktree <G> --h1-worktree <H1> --h2-worktree <H2-r2>` checks source bytes against the handoffs and verifies each destination. It reuses an identical tracked checkpoint or graph already present in J. Ignored G checkpoints are copied once, preserving source-relative paths under the workflow directory. The inventory distinguishes runtime files from August replay files. A partial copy leaves a `.partial` file for inspection. An existing verified copy is reused on a subsequent invocation.

| Source | Files to stage for runtime or August reproducibility |
|---|---|
| G | The 12 G0 and 32 extension task checkpoints, both settings files, G's training-time OD/SVD and feature-fitting provenance, the shared August cohort, and G0a/G0b predictions for day-type replay. G's committed lossless August evidence covers extension rescoring. |
| H1 | The 15 r2 `best.pt` files, the three STGCN graph matrices and descriptions, and the exact r2 settings from the training commit. Preserve the 15 ignored August prediction files for independent replay. |
| H2 | The six `best.pt` files, graph adjacency/diffusion supports, and trained settings. The current J base contains the committed model/support files. Any separate August replay export belongs in the evidence bundle once its checksum is available. |

The script writes `inventory.json` with source commit, relative source and destination paths, and byte SHA-256. The unlocked draft registers 18 models and 32 model/seed runs, with four artifacts per G seed. G5 represents the selected candidate and H8 is omitted. The September key files contain only timestamps, station IDs, horizons and directions, generated from the calendar and fixed F-3 mask. The draft takes the panel digest from the matched validation handoffs. Only the committed final gate hashes the complete panel bytes. Run `python -B -m v2.j_final --root . --dry-run data/interim/v2/j-frozen/manifest-draft.json` to exercise all checkpoint restorations and F-3 scoring on August.

Run `python -B -m v2.j_alerts --root . --attach-draft` for the G5 August threshold evidence. It uses F's both-directions mask and train-only station P95, the existing pooled service-hours P95, and the existing relative/dual labels and routine definition. The four tasks cover both horizons and both label variants on 61,740 August station-hours each (105 stations with both valid directions). Each uses the highest observed August validation score yielding recall of at least 0.7; the realized recalls are 0.7000 (relative, 3,147 positives) and 0.7002 (dual, 1,014 positives). The evidence contains the exact threshold, the legacy quantile-scan threshold and the non-routine alert counts. `--attach-draft` registers the score export as the `alert_validation` hash target and copies the four thresholds into the unlocked draft; the gate recomputes them from that CSV.

The frozen alert policy lists `alert_methods: ["G5_regression_ratio"]`. The direct classifier is recorded under `alert_omitted` with its reason: the v1 LightGBM classifier (`src/42_crowd_main.py`) has persisted scores only for September (`results/clf_backtest_scores_2026-09.parquet`), built on v1 features. No v2 F-3 August scores on the G5 keys and no checkpoint provenance were handed off. Selecting its threshold now would mean training a new, unregistered v2 model. The report therefore keeps the v1 direct-classifier results as a historical comparison and does not freeze it for the September run. The omission is also listed in `results/v2/j_negative_results_and_omissions.csv` together with the optional H8. If a v2 classifier with August scores on identical keys arrives before the lock, add it to `alert_methods`; the gate then requires both methods to share the same August rows.

## August numbers the report cites (r2)

J and the report cite only the r2 H1/H2 runs. r1 is a historical budget diagnostic: every r1 run reached the 20-epoch cap. Values are three-seed macro MAE on the shared August cohort, mean ± sample SD.

| Workflow | Model | Macro MAE |
|---|---|---:|
| H1 | STGCN OD (`H4`) | 90.08 ± 1.77 |
| H1 | STGCN Physical (`H3`) | 91.71 ± 2.96 |
| H1 | STGCN Identity (`H2`) | 93.85 ± 3.58 |
| H1 | TCN (`H1`) | 95.05 ± 1.48 |
| H1 | GRU (`H0`) | 107.61 ± 2.95 |
| H2 | Graph WaveNet fixed OD (`H6`) | 91.06 ± 4.25 |
| H2 | Graph WaveNet Adaptive (`H7`) | 80.36 ± 2.43 |
| G | LightGBM G5 (selected candidate, seed 42) | 66.62 |

H7 − H6 paired by seed is −10.70 ± 4.56 (−5.45, −12.92, −13.71), paired t-test p = 0.0556 with df = 2. All three seeds point the same way, but three seeds cannot support a claim of significance. Stopping time under patience 5 likely accounts for much of H6's SD. The H6 seeds score 87.13, 90.49 and 95.57 at best epochs 39, 33 and 16; seed 2026 stopped at epoch 21 after five noisy epochs without a new best, while the other two kept improving past epoch 30 (`results/v2/validation/h2-validation-r2-summary/epoch_budget.csv`). With three seeds this cannot be separated cleanly from seed variation, so the SD should not be read as evidence that the fixed OD graph is itself unstable. The H1/H2 comparison crosses architectures and is reference-only. The August replay through `v2.j_final --dry-run` must reproduce these committed per-seed scores before the lock.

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

The final entry is `python -B -m v2.j_final --root . --run-final`. The pre-open gate checks:

1. Commit the manifest at `results/v2/locked_manifest.json` with `locked: true` and the SHA of the already-frozen program commit in `git_sha`.
2. The J worktree is clean and the manifest records `git_dirty: false`. The frozen program commit is an ancestor of HEAD. The committed manifest is the sole tree difference between them.
3. Every declared panel, cohort, serialized cohort-key, evaluation config, output schema, model, config and graph file matches its manifest SHA. Run artifact, config and graph hashes must be covered by `hash_targets`. The nonempty `required_comparisons` list covers the frozen registry and the runs cover each comparison's registered seeds.
4. `results/v2/final` is absent or empty, with no prior output in the checked-out Git history. Corrections require a separately recorded reason and re-evaluation scope. A deleted, never-committed output leaves no Git history.

The runner restores all models before asking F to open the panel. It reserves one September execution in the Git common directory as `j-v2-september-2026/state.json`, shared across linked worktrees. Only that reservation grants the production IO call. Every phase is mirrored to `results/v2/j-execution/j-v2-september-2026.json` so the record can be committed. The record goes from `reserved` to `reading` before requesting any panel rows. Success writes all prediction Parquets, I-compatible run sidecars and scores to ignored staging, records the result checksum in `staged`, then publishes the directory and records `complete`.

For an interrupted attempt, preserve the journal and any staged or published output. `failed_before_read` means the reader was never asked to run. `reading` and `failed_after_read` mean September may already have been observed. A `staged` journal can be reconciled against `result.json` and its SHA without running models again. Even a reservation directory without a valid journal blocks another run. Any correction requires a separately reviewed reason and evaluation scope under §4.1. Keep the journal and output inventory when moving the project to a different clone.

### Across clones and machines

The Git-common-directory journal only protects linked worktrees of one clone. Before restoring any model, the entry also requires the `origin` remote, fetches it, and refuses if HEAD or any `origin/*` branch has ever contained `results/v2/final` or `results/v2/j-execution`, or if the branch `j-v2-september-2026` already exists on origin. Every fetch and push URL of origin must name the repository frozen as `origin_url` in the locked manifest. The comparison ignores https versus ssh spelling, user info, ports, letter case and a trailing `.git` or slash. A clone whose origin, or only whose push URL, points at another repository stops before the fetch, so the reservation cannot be made on a decoy. Next, a dry-run push of HEAD to `refs/heads/j-v2-september-2026` checks push access before any model is restored. If it fails, the journal is created as `failed_before_read` with `failed_check: push_access`. Once the local journal is reserved, the entry creates a reservation commit unique to this attempt (HEAD's tree, parent HEAD, a timestamp and a random nonce) and pushes it to `refs/heads/j-v2-september-2026` with `--force-with-lease=refs/heads/j-v2-september-2026:`. That succeeds only if the remote branch does not exist. Because the commit is unique, two checkouts of the same lock commit cannot both see an "up to date" push as success. The push must report a new branch. If the push fails, the run stops as `failed_before_read`. A fresh clone therefore stops before restoration, as do other machines and checkouts that deleted their local journal. `tests/v2/test_j_final.py` covers, on temporary repositories with a local bare origin: a fresh clone after a completed run; output committed on another remote branch; a missing remote and a failed lease; no push access before restoration; each failure cause; two clones of one lock commit; a reservation taken after the checks; and an origin or push URL that points elsewhere. If origin is unreachable, the entry does not run.

A failed dry run or push records `reservation_failure` and says which of three causes it was. After the failure the entry asks origin again with `ls-remote`:

- `already_reserved`: the branch exists, so another checkout holds the reservation. Do not retry; find that run's record.
- `no_permission`: origin answers but refused the push, for example a read-only collaborator, missing credentials or a 403. Fix access, then follow the `failed_before_read` procedure below.
- `network`: origin did not answer, or the error names a network fault. Restore the connection, then follow the same procedure.

`failed_before_read` means the September panel was not opened. After review under §4.1, the attempt may be archived and retried. Move `results/v2/j-execution/j-v2-september-2026.json` to `data/interim/v2/j-attempts/<UTC time>.json`, which is ignored, then remove the journal directory `j-v2-september-2026` from the Git common directory. Fix the cause and run the entry again. Do not commit the record before the retry, for two reasons. The gate allows no commit other than the lock after `git_sha`. A committed execution record also blocks every later run in every clone. After the run, commit the archived attempts under `results/v2/j-execution/attempts/` together with the output. Never clear a `failed_after_read` record. `tests/v2/test_j_final.py` covers this archive-and-retry path.

Server-side protection of the reservation branch is not configured by this code. A repository administrator must add a GitHub branch ruleset for `j-v2-september-2026` that blocks deletion and force pushes. Without it, deleting the branch before the output is pushed would reopen the run for a fresh clone. Nobody may delete the reservation branch. Do not open a pull request from that branch, because auto-delete on merge could remove it.

Procedural rules:

- Run the entry in one designated checkout only: the J worktree on branch `ws/v2-J-report` or its successor. Record which one in the lock commit message.
- After `complete`, immediately commit `results/v2/final/j-v2-september-2026/` and `results/v2/j-execution/j-v2-september-2026.json`, then push them.
- After `failed_after_read`, commit and push `results/v2/j-execution/j-v2-september-2026.json` as it stands. That permanently blocks a second September read in every clone. After `failed_before_read`, review the record under §4.1, then archive it and retry as described above; commit it with the output afterwards.

### Operating checklist: draft, lock, run

1. On a clean J commit that contains the final program, run `python -B -m v2.j_bundle --root . --g-worktree <G> --h1-worktree <H1> --h2-worktree <H2>`, then `python -B -m v2.j_alerts --root . --attach-draft`.
2. Run preflight with `--draft data/interim/v2/j-frozen/manifest-draft.json --verify-entry --replay-august --require-complete --output results/v2/preflight/<name>.json`. It must exit 0 with no fail or pending. Commit only that evidence file and push it.
3. Review the draft: 18 comparisons, 32 runs, the selected candidate G5, omitted H8, the four G5 alert thresholds, `alert_omitted`, `origin_url` naming the shared GitHub repository, and `program_git_sha` equal to the program commit from step 1. In the draft, `git_sha` is also that program commit; step 4 changes `git_sha` to the evidence commit and leaves `program_git_sha` unchanged. The evidence-only commit from step 2 must not change any hashed input.
4. Copy the draft to `results/v2/locked_manifest.json` and set `locked: true` and `locked_at`. Set `git_sha` to the evidence commit before the lock, that is the current HEAD after step 2, because the gate requires the lock to be the only change after `git_sha`. Keep `program_git_sha` as the step 1 program commit. The gate checks that `program_git_sha` is an ancestor of `git_sha` and that only files under `results/v2/preflight/` differ between them. Commit only the manifest, then push.
5. Confirm `git status` is clean, origin is reachable and is the repository in `origin_url`, and the GitHub ruleset protecting `j-v2-september-2026` is in place. Check push access with `git push --dry-run origin HEAD:refs/heads/j-v2-september-2026`; the entry repeats this check and stops before any read if it fails. Then run `python -B -m v2.j_final --root . --run-final` once.
6. Commit and push the output and the execution record as described above, then verify the report and dashboard numbers against them.

On 12/18, review the comparison registry, I and the alert thresholds, stage and rehash the portable bundle, and rerun preflight with `--require-complete`. After resolving the pending checks, review a manifest draft outside the reserved path and commit the formal manifest once. Run each frozen comparison and seed once, then verify report and dashboard numbers against the resulting artifacts.
