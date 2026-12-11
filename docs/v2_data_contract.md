# v2-F data, time, and availability contract

This contract is additive. It does not replace or rewrite v1 data, results, or reproduction commands.

## Forecast row and target-time splits

One prediction is uniquely identified by `(station_id, origin_ts, horizon, direction)`, where `target_ts = origin_ts + horizon` and horizon is 1 or 2 hours. `origin_ts=t` means the observation for hour `t` has completed and is available. `entries` is entry-hour gate volume. `exits` is the destination count of trips indexed by their entry hour; it is not physical exit time.

All splits use `target_ts`, never origin time: train ends 2026-07-31 23:00, validation is 2026-08, and test is 2026-09. Validation windows may use observations before 2026-08. `v2.io.load_panel_for_stage` applies a parquet predicate at read time, and the common builders defensively filter again before feature construction; September is not present in a train/validation model input object. Full-period loading is permitted only for a separately labelled conservation audit. The v2 API refuses test targets by default. J must first freeze `results/v2/locked_manifest.json`, then explicitly unlock a final test run. Existing September v1 results are comparison-only and cannot select v2 settings.

## Calendar and information availability

The shared v2 day type is: 0 workday or make-up workday; 1 ordinary Saturday; 2 Sunday, named/special holiday, or a Saturday inside the Lunar New Year holiday block (a run of consecutive holidays containing a day named 春節 or 除夕, e.g. 2026-02-14 and 2026-02-21). Saturdays of other long weekends without their own holiday name stay class 1. `features.classify_daytype` is authoritative. The old Saturday overwrite is still available with `legacy=True`, and v1 `20_reglib.build` defaults to legacy for exact reproduction.

`past_only` omits all target-hour weather columns, including issued forecasts. `deployable_asof` accepts target-hour forecasts with a verified publication timestamp at or before the forecast origin. Target-hour weather observations and historical forecasts without issuance timestamps require explicit `oracle` mode. Events and typhoon closures in the two conservative modes require a verifiable publication time. The committed forecast and event files lack issuance timestamps, and only three committed typhoon records document an exact announcement time.

Use `build_known_future_covariates(keys, calendar, ...)` from `src/v2/future_covariates.py` with keys `origin_ts, horizon, station_id` and the original source tables. Its model frame contains allowlisted calendar, weather, event and typhoon features plus boolean `*_known` indicators. Unknown, unavailable and not-yet-published records all have a false indicator and identical masked values. The separate `audit_frame()` retains the detailed statuses for data quality checks. G uses the model frame. H accepts the checked object and an explicit feature list through `known_future_rows` and `known_future_columns`. Its `information_mode` must match the object's mode. The horizon axis accepts `(1,)`, `(2,)` and `(1, 2)`.

OD probabilities, SVDs, scalers, profiles, spatial profiles, and crowd thresholds must fit only data at or before 2026-07-31 23:00. The shared cutoff validator accepts timezone-aware configuration values, converts them to Asia/Taipei panel time, and rejects any August/September cutoff; earlier rolling-origin folds remain valid. OD experiments declare one of `full_oracle`, `delayed_1h`, `delayed_2h`, or `entries_only`; the full mode is not a deployment claim.

G's `lag_origin`, `lag_1`, `lag_2` and rolling features use the latest available observation stream. Seasonal lags always reference `target_ts - 24h` and `target_ts - 168h`. Their exit values require the source hour to be available at issuance and the direction to be valid. Under `entries_only`, exit lags and rolling features are missing, while entry history remains available. A monthly OD aggregate is usable only after its final hour.

Precomputed spatial features must match the requested split, day-type convention, OD mode, cutoff and horizon. They use the same stage guard as the tabular input and emit rows for the selected target split. H receives the observation stream together with `x_observed_mask`. Structural invalid directions and intentionally unavailable exits are zero-filled in H only after their missing markers are set. The target and its evaluation mask preserve the original labels. Future-known covariates use the shared as-of contract before tensorization.

The common G input uses one fixed training-window day-type profile for every split. Training rows can contribute to their own profile. Set `legacy_daytype=True` for G0a and `False` for G0b in both tabular and spatial builders. Use the same OD and information modes for both arms. The conservative main comparison uses `entries_only`; an optional v1-like `full_oracle` OD comparison uses that mode for both arms and reports it separately. G0a controls the day-type convention within v2, while the original v1 run retains its own features and evaluation sample. A future causal-profile comparison can use station/day-type/hour counts and sums through each training row's origin, capped at the fold cutoff. Apply the same policy, history start and fallback to both G0a and G0b so the day-type comparison isolates the calendar change.

## Station views and structural missingness

`data/processed/v2/station_mapping.csv` is the only v2 mapping authority. It records every one of the 122 panel names, 118 physical/network nodes, line membership, fixed direction validity, graph index, K-means inclusion, reasons, and source records. `direction_mask.csv` is derived from it.

The 118 network count comes from distinct `station_line_seq.csv` station names. K-means has 108 units: 11 entry-only Y-line gates are excluded; the remaining set includes three split entry/exit name pairs collapsed to physical units. `BL板橋` remains the K-means unit while `Y板橋` is the excluded Y gate. These counts intentionally differ.

Three prefixed names have structurally missing entries (`O景安`, `G大坪林`, `O頭前庄`). Fourteen names have structurally missing exits: the three paired unprefixed names plus eleven Y-line entry-only gates. These are not true zero demand. V2 primary comparisons keep all 122 names and apply the fixed mask to loss and metrics. Physical aggregation is supplementary and must preserve entry and destination-trip totals before and after merging.

The v2 total-flow crowd threshold is defined only where both directions are valid. Incomplete-direction stations are excluded from threshold fitting and total-flow evaluation; changing their placeholder values cannot make them eligible. V1 threshold code remains unchanged. Masked metrics require finite truth and prediction on every fixed-valid sample, so a model cannot reduce its denominator by omitting difficult predictions.

## Shared inputs, outputs, and isolation

`src/v2/common_input.py` emits tabular rows for G and tensors shaped `[sample, lookback, station, direction]` for H. A single-horizon G validation frame has 744 origins. The joint 24-hour-lookback comparison uses 743 origins, excluding August 31 23:00 for h1 and August 1 00:00 for h2 relative to the respective single-horizon target sets. Both excluded hours are in service. Predeclare the common lookback and call `build_regression_cohort` on the panel and mapping before examining predictions. `score_regression` uses this fixed station/origin/target/horizon/direction sample and derives truth from the reference panel. It refuses missing or inconsistent rows and requires matching `information_mode` and `od_information_mode` on every prediction. Prediction output outside the sample can be kept for separate analyses. The model/seed-level summary reports each task separately; take the equal-weight average of the four MAEs for joint selection.

F owns these contracts and transformations. G owns model-specific feature selection and must call the OD/spatial mode before fitting; H1 owns model consumption of `x_observed_mask`, fixed target masks, and `known_future`; I consumes only exported prediction rows. This F change does not train G/H, choose a feature mode, or claim that a future-known source is deployable when its release time is unknown.

Quick, validation, and backtest runs write only below their own `results/v2/<stage>/<run_id>` and `data/interim/v2/{quick|formal}` locations. F/G/H cannot write `results/v2/final`; J owns it. Cache keys include data hash, fit cutoff, horizon, graph and feature settings, weather mode, mask version, code version, and the data contract version from `configs/v2/data_contract.json`.

`v2-F-3` identifies the Lunar New Year Saturday classification and the target-relative seasonal lag fix. Set run metadata's `contract_version` to `v2.contracts.CONTRACT_VERSION` for new runs. Regenerate features produced under the earlier contract before using them in a v2-F-3 comparison.

The evaluator uses PR #27's service mask and metric functions from `src/metrics.py`: target hours 01–05 are excluded, and hour 00 is retained. MASE scales use only eligible stations and training hours, with the same 168-hour seasonal naïve definition. Preserve separate results for v1 PR #14 and any later v2 Link Load run; the observed-input estimate is “actual-entry-imputed load.”

## Final test handoff to J

Use `locked: true`, full `git_sha`, `panel_sha256`, `cohort_sha256`, `evaluation_config_sha256`, and `runs` entries with `model_id`, `seed`, `artifact_sha256`, and `config_sha256`. Record `alert_thresholds` explicitly (empty for a regression-only manifest). The stage-aware loader checks the manifest structure and actual panel hash before opening the test panel. The J runner must additionally verify the checked-out version, expected cohort keys (without labels), checkpoint/config hashes and actual alert policy against that manifest before scoring.

## Local acceptance

Run `python -m unittest discover -s tests/v2` and `python src/50_check_report_numbers.py --strict` from the checkout. The real panel was verified with PyArrow 26.0.1; PyArrow 19.0.0 failed to decode the committed parquet in the Windows environment. A real-data validation smoke should use `load_panel_for_stage(..., "validation")` and preserve the fixed cohort without training or writing formal results.
