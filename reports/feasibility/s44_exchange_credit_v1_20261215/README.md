# s44_exchange_credit_v1_20261215

> **Status:** `STOPPED` · **Final Stage:** `C` · **Decision:** `STOP_CAL` · **Wall:** `4803.4s` (`1.334h`) · **GPU:** `1.0776 GPUh` (`<= 3.70 GPUh`).

Offline complete-video evaluation (`F` vs reverse SAM 2.1 `R->B` exchange credit). All models solve closed-form `587`-coeff weighted ridge once per fold (`0` gradient steps; zero epochs curve).

## 1. Stage Progression Summary

- **Stage A (`PASS`):** `23/23` repo locks + `40/40` F replay parity (`264,279` train32 / `78,531` dev8 rows) + `8` fixtures (`max_err=4.44e-16`) + `100` `Random(73)` (`max_err=2.22e-16`) + isolated 96f GPU smoke on `dancetrack0001` (`9.98 FPS`, `2.79 GiB`).
- **Stage B (`PASS_TO_C`):** `32/32` `train32` reverse SAM (`1.0734 GPUh`), `1350` switches (`386` true-gap `dt>=2` B candidates), `max_weak_m = 251`, blind bundle locked before GT.
- **Stage C (`STOP_CAL`):** `train32` calibration (`21` unique scored sets, F parity diff `0.00e+00`). Selected `PHI = PHI_OFF` (`OOF HOTA = 81.272388` vs `F`, `dHOTA = +0.000000`, `dAssA = +0.000000`), `PHI != END` on `0/32` videos; `WITNESS = 80.679363` (GT diag only).
- **Stage D:** `NOT_RUN` (cleanly skipped after stopping rule).

## 2. Export Verification

- CSV-to-JSON read-back: `6237` metric cells checked directly from disk CSVs vs source JSONs (`max_abs_diff = 0.000e+00`).
- All metrics reported at full TrackEval precision (`0–100` scale); missing scopes left blank with explicit `missing_reason`.
