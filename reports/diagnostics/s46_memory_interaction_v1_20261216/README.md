# s46_memory_interaction_v1_20261216

> **Final Stage:** `C` · **Decision:** `STOP_CURRENT_METHOD` · **Wall:** `1776.3s` (`0.493h`) · **GPU:** `0.4863 GPUh` (`<= 3.00 GPUh`).

- **Stage A (`PASS_TO_B`):** `32/32` seqs (`34,231` frames), `5901` distinct events (`11802` queries), `32/32` videos, min fold events `1265`, offline fixtures passed.
- **Stage B (`PASS_TO_C`):** Physical GPU `1` (`NVIDIA GeForce RTX 4090 D`, `2.14 GiB <= 18.0 GiB`), `12403` backbone frames, `25716` prompts, `13376` chains, `66635` reads; math & first-event audit passed.
- **Stage C (`STOP_CURRENT_METHOD`):** Best non-FULL `B* = DIRECT` (`NLL = 0.210544`), `FULL NLL = 0.207709` (`diff = +0.002836` nat/q >= `0.010`), folds `4/4` (`>=3`), videos `21/32` (`>50%`), `pos12 acc delta = +0.001228` (`>=+0.02`), `cls0 FOR delta = +0.001757` (`<=+0.005`).
