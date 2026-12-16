# s47_online_lifecycle_v1_20261216

> **Status:** `STOPPED` · **Final Stage:** `A1` · **Decision:** `INCONCLUSIVE` · **Total Wall:** `372.0s` (`0.1033h`) · **Total GPU:** `0.101760 GPUh` (`<= 6.00 GPUh`).

- **Stage A0 (`PASS_TO_A1`, CPU `5.648s`):** `28/28` repo locks verified, `24/24` historical S42-004 `MIX/DET/MK3` hashes matched, `7,565` frames locked, all `s47_lifecycle_v1.json` offline fixtures passed.
- **Stage A1 (`INCONCLUSIVE`, GPU 1 `0.101760 GPUh` across r0+r1, `0/5` untouched):**
  - `r0` (`stage_a1_parity_smoke`, `38.6394s`): exited `1` on PyTorch 2.5 `register_forward_hook(..., with_kwargs=True)` 4-arg signature; consumed the single allowed compatibility repair (`repair_001`).
  - `r1` (`stage_a1_parity_smoke_r1`, `327.6973s`): control-flow reached line 348 without raising (`run_s0_parity_suite`, `K={1,2,4,6}` FP32+BF16 multi-anchor parity, `run_a1_edge_tests`, and `prefix200`), though `parity_fp32_bf16.json`, `parity.csv`, `smoke.json`, and `projection.json` were **not** persisted on disk because execution exited at `scripts/s47_parity.py:348` (`AssertionError: S0 0020 smoke RAW sha mismatch`).
  - **CPU Diagnosis:** `S0_0020_full.npz` (`18476` rows) matches `S36 dancetrack0020.npz` (`18423` rows) bit-for-bit on frames `1..95` and first diverges at `f=96 tid=38` (`S47 ell=-0.3926` vs `S36 ell=19.625`) because `s47_engine.py` omitted `s36_engine.py:782-808` (re-prompting active matched tracks when `not has_mask` / `cur_ell <= 0.0`). Per protocol `compatibility_repairs: 1`, stopped immediately without a 2nd code retry.
- **Stages B & C (`NOT_RUN`):** `88` rollouts, `272` predictions, and TrackEval scoring cleanly skipped; `dev8` GT never accessed (`gt_read = false`).
- **Independent Audit & Claim Boundaries:** See [`EXPERIMENT_AUDIT.md`](EXPERIMENT_AUDIT.md) (`PASS_WITH_CAVEATS`, `independent_reproduction: NOT_RUN`) and [`CLAIMS_FROM_RESULTS.md`](CLAIMS_FROM_RESULTS.md) (没有工程证据的分支不作科学否定).
