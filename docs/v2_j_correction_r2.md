# J September run correction r2

Recorded 2026-12-17 under research plan §4.1 ("如果發現錯誤需記錄原因、修正版版本及重新評估的範圍").

## What happened in attempt `j-v2-september-2026`

| Item | Value |
|---|---|
| Lock commit | `062d970ab5a87ed309349aa59c324d4ede643c2e` (evidence `2653182`, program `d8fbe4c`) |
| Entry | `python -B -m v2.j_final --root . --run-final` |
| Reservation | `refs/heads/j-v2-september-2026` at `d78654ef272ae253b9fbb3e47ce3e62975997d7c`, kept on origin |
| Journal | `reserved` 06:24:30.93Z → `reserved_remote` 06:24:35.70Z → `reading` 06:24:35.70Z → `failed_after_read` 06:24:35.73Z |
| Error | `ResultContractError: use v2.j_final for the production test panel` |

An earlier invocation the same day used an interpreter without `torch`. It failed inside `prepare_bundle`, before the journal, the reservation and any read, and left no state.

## Cause

`python -m v2.j_final` executes `src/v2/j_final.py` as the module `__main__`. `run_once` minted `_ReadPermit` from that copy. `src/v2/io.py` checks the permit with `from .j_final import check_test_read`, which imports a second module object `v2.j_final` with its own `_ReadPermit` class. `isinstance(permit, v2.j_final._ReadPermit)` was therefore false and the reader refused. The synthetic tests called `run_once()` directly and never went through `-m`.

## Why September was not observed

`load_panel_for_stage(..., "test")` (`src/v2/io.py`) runs, in order:

1. `require_locked_manifest(locked_manifest)`
2. `check_test_read(...)` (line 24) — raised here
3. `file_sha256(path)` (line 25)
4. `pd.read_parquet(path, ...)` (line 30)

The panel file was neither hashed nor opened. The journal says `panel_read_may_have_occurred: true` because the runner marks `reading` before calling the reader, by design. No staging output was written (`data/interim/v2/j-v2-september-2026-staging/` is empty), and the 27 ms between `reading` and failure leave no room for a 22 MB Parquet read. Nothing about the September panel informed this correction.

## Correction

- `src/v2/j_final.py`: the `__main__` block delegates to `v2.j_final.main`, so one module owns `_ReadPermit` and `check_test_read`. Models, features, thresholds, comparisons, seeds, evaluation config and output schema are unchanged.
- `tests/v2/test_j_final.py`: `ModuleEntryTests` covers the `-m` entry and the duplicate-class rejection; both fail on the old entry.
- New run id `j-v2-september-2026-r2` with its own Git-common-dir journal, staging directory and reservation branch `refs/heads/j-v2-september-2026-r2`. The r1 journal and branch are not deleted. The r1 lock moves to `results/v2/superseded/`.
- The r1 execution record is archived to `data/interim/v2/j-attempts/` for the run and committed afterwards under `results/v2/j-execution/attempts/`, as for an archived attempt.
- Re-evaluation scope: the complete frozen registry (18 comparisons, 32 runs), exactly as locked for r1. The bundle is restaged from the same G/H1/H2 source commits and preflight is rerun before the r2 lock.
