# s45_native_path_cut_v1_20261216

> **Status:** `STOPPED` · **Final Stage:** `B` · **Decision:** `STOP_TRAIN` · **New Wall:** `725.1s` (`0.201h`) · **New GPU:** `0.0000 GPUh` (`<= 1.00 GPUh`).

- **Stage A (`PASS_TO_B`):** `18` S45 + `23` S44 locks verified, `6` integer + `3` one-track fixtures (`max_err=2.22e-16`), `300` `Random(73)` brute-force checks, blind `train32` partition/features locked (`1158` cells, `5706` pair terms).
- **Stage B (`STOP_TRAIN`):** `train32` 4-fold 300-coeff quadratic ridge + `13` arms (`F/R` parity `0.00e+00`). Best parent = `R`, best native control = `VIDEO`. Gate B: `dHOTA vs parent = -0.492311` (`>=+0.25`), `dAssA = -1.063412` (`>0`), `dHOTA vs SPLIT = +0.325722` (`>=+0.15`), `dHOTA vs best_ctrl = -0.511324` (`>0`), mixed anchor videos = `30/32` (`>=4`).
- **Stage C:** `NOT_RUN` (cleanly skipped after `STOP_TRAIN`).
- **Export parity:** `3861` read-back CSV cells checked against raw TrackEval JSONs (`max_abs_diff = 0.000e+00`).
