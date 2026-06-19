# Release Checklist

Complete these items before making the repository public.

## Required metadata

- [ ] Confirm the software citation metadata is accurate.

## Privacy check

- [ ] Confirm no private raw CSV files are present.
- [ ] Confirm no processed private arrays are present.
- [ ] Confirm no participant names or personal identifiers are present.
- [ ] Confirm no precomputed result tables or data-derived result figures are present.
- [ ] Confirm no model weight or TFLite files are present.

## Reproducibility check

- [ ] Run UCI-HAR training or smoke test.
- [ ] Run UCI-HAR evaluation for a locally generated Keras model.
- [ ] Confirm TFLite INT8 model loads on Raspberry Pi.
- [ ] Confirm hardware wiring in `docs/HARDWARE.md`.
- [ ] Confirm `README.md` command examples match the final environment.

## GitHub release

- [ ] Create GitHub repository.
- [ ] Push local Git repository.
- [ ] Add repository topics: `human-activity-recognition`, `imu`, `raspberry-pi`, `tensorflow-lite`, `edge-ai`.
- [ ] Keep the repository private until the release timing is approved.
