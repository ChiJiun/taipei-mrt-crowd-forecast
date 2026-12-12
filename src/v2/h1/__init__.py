"""Issue #18 integration surface for the v2-F-3 regression comparison.

Load August via v2.io.load_panel_for_stage and call data.prepare_data with
the station mapping, calendar and original covariate tables. Read
DeepData.feature_sizes as (historical, decoder, static). The factory passed
to trainer.fit returns a PyTorch module with:

    forward(history[B,24,N,Fhist], decoder[B,2,N,Fdecoder], static[N,Fstatic])
        -> standardized predictions[B,2,N,2]

The model can own its graph support buffers and learned parameters. N uses
DeepData.station_order, horizon order is (1, 2), and direction order is
(entries, exits). The historical channels are scaled flow, followed by
observed flags for each direction. The decoder column order is available in
DeepData.decoder_columns. The static channels are the fixed direction flags.

trainer.fit owns seeding, masked loss, augmentation-free validation,
early stopping and output. Pass the original run metadata/configuration and
resume=True to continue from last.pt at an epoch boundary. Use
trainer.restore_model on best.pt to restore weights and obtain fitted scaler
metadata. Pass data= to check station order, decoder columns and fitted data
identity. Each run includes predictions.parquet, scores.csv, curve.csv and
run.json. Training uses all hours and validation scores use service hours on
the frozen F cohort and the raw count scale.

The committed H1 configuration uses past_only/entries_only and disables
weather, events and typhoon, matching the G0 external-source policy. Pass
data.ExternalFeatures and the corresponding source tables to opt in. The
trainer records the source policies and fitted decoder columns. Origin-hour
analysis weather has unverified release timing and is restricted to quick runs.
As-of events, forecasts and typhoon inputs follow the shared availability
checks. The fixed training-window direction profiles follow G0 and training
rows can contribute to their own profile.
"""
