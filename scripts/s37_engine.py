#!/usr/bin/env python3
"""S37 parameterized SAM 2.1 Large + M3 tracker engine (supports arbitrary img_root & det_root)."""

from pathlib import Path

import s36_engine as _s36
from s36_engine import CleanSamModels, S0Config, emit_arm_from_cache, write_mot_txt


class _CleanImgDir(type(Path())):
    def glob(self, pattern: str):
        return (p for p in super().glob(pattern) if not p.name.startswith("._"))


def run_s0_sequence_paths(
    models: CleanSamModels,
    img_root: Path,
    det_root: Path,
    seq: str,
    cfg: S0Config,
    max_frames: int | None = None,
    use_rule_ctrl: bool = False,
    use_amodal_mlp: bool = False,
    save_cache_path: Path | None = None,
) -> dict:
    """Delegate directly to verified S36 persistent SAM 2.1 Large rollout with custom img_root/det_root."""
    orig_seq_paths = _s36.seq_paths
    _s36.seq_paths = lambda _split, s: (_CleanImgDir(Path(img_root) / s / "img1"), Path(det_root) / s)
    try:
        return _s36.run_s0_sequence(
            models=models,
            split="custom",
            seq=seq,
            cfg=cfg,
            max_frames=max_frames,
            use_rule_ctrl=use_rule_ctrl,
            use_amodal_mlp=use_amodal_mlp,
            save_cache_path=save_cache_path,
        )
    finally:
        _s36.seq_paths = orig_seq_paths


__all__ = [
    "CleanSamModels",
    "S0Config",
    "emit_arm_from_cache",
    "run_s0_sequence_paths",
    "write_mot_txt",
]
