# s43_shared_view_cycles_v1_20261215

> **Status:** `STOPPED` · **Decision:** `STOP_SUPPORT` · **Stage Executed:** Stage A only (CPU `0.0 GPUh`, `0` GPU probes, `111.2s` wall, `max RSS 1141.3 MiB`).

## 1. Stage A Engineering Verification (`PASS`)

- **Provenance & Locks:** Split (`dd0b7fef...`), fixture (`20b6740f...`), S42 locks (`b0c3b4a2...`, `9a3d884e...`), S40 `clamped_alpha = 0.9076528040395438`, and local `dinov2_vitb14_reg` (`346,393,545` B, `sha256: 73182a08...`) verified cleanly on CPU.
- **Exact `dev8` MK3 Byte Parity:** Replayed MK3 matches S42-004 locked MK3 `8/8` files bit-for-bit (`78,531` rows).
- **Unit & Contract Verification:** All `7` fixtures (`s43_cycle_contract_v1.json`) + `300` random brute-force DP checks (`k=2,3,4 x 100`, `seed 73`), `224x112` `RAW/BOX/MASK/SHIFT` rendering checks, swap+restore bijection, `>8` skip, and `dancetrack0012` `81`-block `MOTION` prefix-truncation parity passed.

## 2. Blind Candidate Graph Census (Prior to Any GT)

- **`motion_train32` (`32` seqs, `34231` frames):** `2,271` cuts, `2,025` cuts with candidates, `3,444` eligible `<=8`-vertex components (`250` components / `3,252` vertices `>8` skipped), `11151` 2-cycles / `6464` 3-cycles / `6410` 4-cycles, `13392` participating nodes (`40176` crop rows).
- **`motion_dev8` (`8` seqs, `7565` frames):** `501` cuts, `347` cuts with candidates, `629` eligible `<=8`-vertex components (`188` components / `2,206` vertices `>8` skipped), `2961` 2-cycles / `2872` 3-cycles / `4138` 4-cycles, `2974` participating nodes (`8922` crop rows).

## 3. Stage A Opportunity Gate (`motion_train32`, TrackEval `COMBINED_SEQ`)

| Condition | Scope | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASE` | `motion_train32` | 34231 | 81.272388 | 90.401530 | 73.091614 | 83.240683 | 95.816392 | 1027 | 3313 | 6865 | 1769 |
| `WITNESS` (GT diag, 46 cycles / 95 moved) | `motion_train32` | 34231 | 82.483053 | 90.271378 | 75.391787 | 84.925673 | 95.808178 | 1063 | 3306 | 6858 | 1768 |

| Opportunity Gate Criterion | Required | Observed | Pass |
|---|---|---|---|
| `WITNESS - BASE HOTA` | `>= +2.00` | `+1.210666` | `FAIL` |
| `WITNESS - BASE AssA` | `>= +3.00` | `+2.300173` | `FAIL` |
| `Strict video HOTA wins (train32)` | `>= 8/32` | `12/32` | `PASS` |

- **Decision: `STOP_SUPPORT`** — Stages B (`GPU`), C (`train32 cal`), and D (`dev8 14 arms`) were cleanly skipped (`0.0 GPUh`, zero `dev8` GT access, zero `dev8` inference).
