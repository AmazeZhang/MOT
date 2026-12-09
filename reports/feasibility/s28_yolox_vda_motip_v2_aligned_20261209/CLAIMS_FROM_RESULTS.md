# S28 Claims & Scope Boundaries

- Decision recorded: **`CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`** (Stage A gate: `PASS`, promotion gate: `False`).
- Scope: Single-seed (`seed 13`) controlled comparison of `YOLOX_MOTIP_BASE_V2` vs `YOLOX_VDA_MOTIP_OUR_V2` on frozen S26 `train40 YOLOX-X 800x1440` (`DetA=82.595`) and `PAFPN 7x7x256` features.
- Restrictions: `val25` has prior S16–S27 exposure; single seed provides no multi-seed variance estimate; offline CLEAR case snippets are independent-rollout descriptions; `independent_reproduction: NOT_RUN`.
