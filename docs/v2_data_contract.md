# v2-F data, time, and availability contract

This contract is additive. It does not replace or rewrite v1 data, results, or reproduction commands.

## Forecast row and target-time splits

One prediction is uniquely identified by `(station_id, origin_ts, horizon, direction)`, where `target_ts = origin_ts + horizon` and horizon is 1 or 2 hours. `origin_ts=t` means the observation for hour `t` has completed and is available. `entries` is entry-hour gate volume. `exits` is the destination count of trips indexed by their entry hour; it is not physical exit time.

All splits use `target_ts`, never origin time: train ends 2026-07-31 23:00, validation is 2026-08, and test is 2026-09. Validation windows may use observations before 2026-08. `v2.io.load_panel_for_stage` applies a parquet predicate at read time, and the common builders defensively filter again before feature construction; September is not present in a train/validation model input object. Full-period loading is permitted only for a separately labelled conservation audit. The v2 API refuses test targets by default. J must first freeze `results/v2/locked_manifest.json`, then explicitly unlock a final test run. Existing September v1 results are comparison-only and cannot select v2 settings.

## Calendar and information availability

The shared v2 day type is: 0 workday or make-up workday; 1 ordinary Saturday; 2 Sunday or named/special holiday. `features.classify_daytype` is authoritative. The old Saturday overwrite is still available with `legacy=True`, and v1 `20_reglib.build` defaults to legacy for exact reproduction.

Target-hour observed weather is oracle. The deployable baseline uses past observations only. The committed historical forecast files have no issuance timestamp, so their status is `unknown_release_time` and they are masked in deployable joins. Event files also lack `published_at`; event schedules and scale are therefore unknown unless a release timestamp is added. Typhoon closures use `typhoon_release_times.csv`: only three records with an explicit 20:00 announcement are known as-of; two remain unknown. Missing publication time is never imputed as “the night before.”

OD probabilities, SVDs, scalers, profiles, spatial profiles, and crowd thresholds must fit only data at or before 2026-07-31 23:00. The shared cutoff validator accepts timezone-aware configuration values, converts them to Asia/Taipei panel time, and rejects any August/September cutoff; earlier rolling-origin folds remain valid. OD experiments declare one of `full_oracle`, `delayed_1h`, `delayed_2h`, or `entries_only`; the full mode is not a deployment claim.

The mode is material, not metadata only. G receives current entries plus exits from t, t-1, t-2, or missing according to the declared mode, and exits-derived spatial features are recomputed from that view. H receives the same convention in its history tensor, together with `x_observed_mask`; structural invalid directions and intentionally unavailable exits are zero-filled only after their missing markers are set. Targets retain the fixed evaluation mask. Future-known covariates are first filtered by the same as-of row contract used by G and can then be tensorized without a second availability decision for H.

The common G input currently uses one fixed training-window day-type profile for every split. This is bounded by the training cutoff but, for rows inside training, is not an expanding profile. Any expanding-profile G variant must be named separately; comparisons must keep the profile convention identical across candidates.

## Station views and structural missingness

`data/processed/v2/station_mapping.csv` is the only v2 mapping authority. It records every one of the 122 panel names, 118 physical/network nodes, line membership, fixed direction validity, graph index, K-means inclusion, reasons, and source records. `direction_mask.csv` is derived from it.

The 118 network count comes from distinct `station_line_seq.csv` station names. K-means has 108 units: 11 entry-only Y-line gates are excluded; the remaining set includes three split entry/exit name pairs collapsed to physical units. `BL板橋` remains the K-means unit while `Y板橋` is the excluded Y gate. These counts intentionally differ.

Three prefixed names have structurally missing entries (`O景安`, `G大坪林`, `O頭前庄`). Fourteen names have structurally missing exits: the three paired unprefixed names plus eleven Y-line entry-only gates. These are not true zero demand. V2 primary comparisons keep all 122 names and apply the fixed mask to loss and metrics. Physical aggregation is supplementary and must preserve entry and destination-trip totals before and after merging.

The v2 total-flow crowd threshold is defined only where both directions are valid. Incomplete-direction stations are excluded from threshold fitting and total-flow evaluation; changing their placeholder values cannot make them eligible. V1 threshold code remains unchanged. Masked metrics require finite truth and prediction on every fixed-valid sample, so a model cannot reduce its denominator by omitting difficult predictions.

## Shared inputs, outputs, and isolation

`src/v2/common_input.py` emits leakage-safe tabular rows for G and tensors shaped `[sample, lookback, station, direction]` for H. Both retain one station order and the fixed `[station, direction]` mask. A single-horizon G validation frame has 744 origins; joint h1/h2 G comparisons call `align_common_origins` and use the same 743 origins as H. Comparisons of the same target/direction must use identical station/origin/target keys. I and evaluation consume the prediction schema in `src/v2/contracts.py`, including model, seed, split, information mode, and panel version.

F owns these contracts and transformations. G owns model-specific feature selection and must call the OD/spatial mode before fitting; H1 owns model consumption of `x_observed_mask`, fixed target masks, and `known_future`; I consumes only exported prediction rows. This F change does not train G/H, choose a feature mode, or claim that a future-known source is deployable when its release time is unknown.

Quick, validation, and backtest runs write only below their own `results/v2/<stage>/<run_id>` and `data/interim/v2/{quick|formal}` locations. F/G/H cannot write `results/v2/final`; J owns it. Cache keys include data hash, fit cutoff, horizon, graph and feature settings, weather mode, mask version, and code version.

The service-hour interface matches teammate commit `6e9d5aa`: target hours 01–05 are excluded; hour 00 is retained. PR #14 remains separate. V2 Link Load integration should read this mapping dynamically and call the observed-input output “actual-entry-imputed load,” not observed section/transfer load.
