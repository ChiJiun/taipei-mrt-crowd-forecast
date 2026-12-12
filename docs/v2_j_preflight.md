# J preflight and result-contract handoff

This is an unlocked technical draft for Issue #20. It is deliberately limited to August validation metadata, committed artifacts, and synthetic tests. It does not authorize September access and it is not a substitute for `results/v2/locked_manifest.json`.

## Current handoff status

| Workflow | Architecture / model IDs | August artifacts available now | Still required before lock |
|---|---|---|---|
| G | LightGBM `history-only`, `G0a`, `G0b` | Tracked metadata plus 12 read-only gitignored fitted artifacts in the G worktree | G1–G5; validation-selected G7 or explicit no-combination decision; every selected and mandatory comparison's fitted artifact/config hash |
| H1 | GRU `H0`; TCN `H1`; STGCN `H2` Identity, `H3` Physical, `H4` OD | Interface and configuration only | Formal 3-seed handoff, checkpoints, graphs, settings, per-seed scores, and selection record |
| H2 workflow | Graph WaveNet `H6` fixed OD, `H7` Adaptive | `j_handoff.json`, six committed `best.pt` files, graph/support artifacts, 3 seeds | No model-selection claim may be changed after lock; preserve the negative/null graph findings |
| I | Dashboard / offline delivery | Existing v1/demo work is outside this preflight | Issue #36 v2 ingestion contract and offline acceptance evidence |

The label “H2” is overloaded in the research plan. In all J tables, `workflow=H1, model_id=H2, architecture=STGCN, graph=identity` means the STGCN Identity control. `workflow=H2, architecture=Graph WaveNet` means the Graph WaveNet workstream, whose current model IDs are H6 and H7.

## Re-run the sealed preflight

From the J checkout, run:

```powershell
$env:PYTHONPATH = "src"
python -m v2.j_preflight `
  --root C:\Users\clair\.codex\worktrees\v2-j-report\taipei-mrt-crowd-forecast `
  --g-worktree C:\Users\clair\.codex\worktrees\v2-g-lightgbm\taipei-mrt-crowd-forecast `
  --output C:\Users\clair\.codex\worktrees\v2-j-report\taipei-mrt-crowd-forecast\results\v2\preflight\j-preflight.json
```

The command reads G's gitignored artifacts in place and does not copy them. It checks the F-3 contract, July fit cutoff, August cohort, checkpoint/config/graph hashes, fixed seeds, and conservative information scope. It exits nonzero on a failed check. Add `--require-complete` during the 12/18 lock review so unresolved G, H1, I, or threshold handoffs also block progress.

G records the raw Parquet file SHA-256 for its cohort. H2 records SHA-256 over the ordered evaluation-key CSV. These values are expected to differ. J reconstructs `station_id, origin_ts, target_ts, horizon, direction` from G's Parquet and checks both explicit LF and CRLF serializations against H2. The matching serialization and all three hashes are retained as evidence.

## Scope and language that must survive into report and slides

| Scope | Count | Meaning |
|---|---:|---|
| v1-compatible | 122 | Original station names and historical v1 evaluation; comparison-only |
| v2-masked | 122 | Original names with the fixed direction mask; primary model comparison |
| Physical network | 118 | Verified physical nodes; supplementary network/dashboard scope |
| Station-type K-means subset | 108 | Units admitted to the existing five-cluster analysis; not a network-node count |

Link Load is an estimated load obtained by applying a fixed assignment to actual or predicted station entries. It is not observed section load and is not a validation of station-transfer load accuracy. Keep the v1 source and any later v2 analysis separate.

Do not hide failed or non-improving G features, a GNN that does not beat LightGBM, weak graph agreement, omitted experiments, or incomplete handoffs. The `negative_results_and_omissions` table in `configs/v2/j_results_contract.json` is mandatory. When discussing Issues #30, #31, or #37, cite the committed v1 artifact and source commit explicitly; do not present it as a v2 sealed-test finding.

## 12/18 lock sequence

1. Integrate the final G/H1/I handoffs and the reused #27 evaluation outputs without changing validation-selected decisions.
2. Re-run this command with `--require-complete`; resolve every failure and pending item.
3. Freeze the checked-out Git SHA, panel hash, ordered cohort-key hash and serialization, evaluation/output-schema hashes, every selected and mandatory checkpoint/config/graph hash, seeds, alert thresholds, information scope, and required comparisons.
4. Review the proposed manifest while it is still a draft outside the reserved path. Only after sign-off, create `results/v2/locked_manifest.json` once with `locked: true`.
5. Run the final entry point, which must verify the manifest before it loads the September panel. Execute every predeclared comparison and seed once; do not select or tune from September results.
6. Export the unified result rows for I, fill the report/slide tables from traced outputs, preserve negative results, and run strict cross-artifact number checks.
