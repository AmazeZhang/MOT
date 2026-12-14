#!/usr/bin/env python3
"""S38 M3: Direct reuse of verified S37/S36 12K AmodalRefinerMLP across DanceTrack & SportsMOT."""

from s37_amodal import (
    AmodalRefinerMLP,
    FEAT_DIM,
    MAX_PARAMS,
    apply_amodal_delta,
    build_amodal_feature,
    build_features_from_cache_npz,
    build_training_arrays,
    decode_delta_batch_np,
    decode_delta_torch,
    giou_loss,
    load_gt_by_frame,
    train_amodal_model,
)

__all__ = [
    "AmodalRefinerMLP",
    "FEAT_DIM",
    "MAX_PARAMS",
    "apply_amodal_delta",
    "build_amodal_feature",
    "build_features_from_cache_npz",
    "build_training_arrays",
    "decode_delta_batch_np",
    "decode_delta_torch",
    "giou_loss",
    "load_gt_by_frame",
    "train_amodal_model",
]
