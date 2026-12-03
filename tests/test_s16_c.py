"""CPU acceptance checks for the S16 C runtime gate."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_s16_c import CONDITIONS, PROTOCOL, common_config, model_config, sample_identity, shared_parameter_sha, validate_assets
from run_s16_stage_a import RUN_ROOT, json_dump, sha256_file
from s16_c_core import DualScaleContext, detector_attributes, occlusion_choices, occlusion_loss


def synthetic():
    rng = torch.Generator().manual_seed(100)
    shape = (1, 1, 5, 3)
    box = torch.rand((*shape, 4), generator=rng) * 0.1 + 0.3
    features = torch.randn((*shape, 256), generator=rng)
    time = torch.arange(shape[2])[None, None, :, None].expand(shape)
    words = torch.arange(shape[3])[None, None, None, :].expand(shape)
    mask = torch.zeros(shape, dtype=torch.bool)
    return dict(
        trajectory_features=features.clone(), unknown_features=features.clone(), trajectory_boxes=box.clone(),
        unknown_boxes=box.clone(), trajectory_masks=mask.clone(), unknown_masks=mask.clone(),
        trajectory_times=time, unknown_times=time,
        trajectory_id_labels=words, unknown_id_labels=words,
        trajectory_detector_attrs=detector_attributes(box, torch.full(shape, 0.8), ~mask),
    )


def torch_copy(info):
    return {key: value.clone() for key, value in info.items()}


def run_acceptance():
    if torch.cuda.is_available():
        raise RuntimeError("CPU acceptance requires CUDA visibility disabled")
    torch.set_num_threads(2)
    validate_assets()
    config = common_config(RUN_ROOT / "attempts/s16_c_cpu_acceptance_v1")
    from types import SimpleNamespace
    fixture = SimpleNamespace(sample_infos=[{"sequence": "test", "frame_idxs": [0, 1, 2]}])
    assert len(sample_identity(fixture)) == 64
    torch.manual_seed(13)
    clean, _ = model_config(config, CONDITIONS[0])
    torch.manual_seed(13)
    tier1, _ = model_config(config, CONDITIONS[1], enabled=False)
    sha = shared_parameter_sha(clean)
    assert sha == shared_parameter_sha(tier1)
    example = synthetic()
    with torch.no_grad():
        clean.eval()
        tier1.eval()
        def decode(model, info):
            data = model(seq_info=info, part="trajectory_modeling")
            return model(seq_info=data, part="id_decoder")[0]
        first = decode(clean, torch_copy(example))
        second = decode(tier1, torch_copy(example))
        assert torch.equal(first[:, :, 1:], second[:, :, 1:]), "disabled model differs from the native decoder"
        assert bool(torch.isfinite(first[:, :, 1:]).all())

        tier1.trajectory_modeling.enabled = True
        tier1.train()
        first = decode(tier1, torch_copy(example))
        perturbed = torch_copy(example)
        for name in ("trajectory_features", "trajectory_boxes", "trajectory_detector_attrs", "unknown_features", "unknown_boxes"):
            perturbed[name][:, :, 3:] += 0.75
        second = decode(tier1, perturbed)
        assert torch.equal(first[:, :, 1:3], second[:, :, 1:3]), "future perturbs past predictions"

        training_payload = torch_copy(example)
        supervision = {}
        training_payload["s16_supervision"] = {**supervision, "true_ids": example["unknown_id_labels"]}
        decode(tier1, training_payload)
        nce, anchors = tier1.trajectory_modeling.auxiliary
        assert anchors > 0 and nce.isfinite(), "NCE did not survive input dictionary copies"

        # Runtime decoder consumes native tracker labels, without observations from the annotation loader.
        tier1.eval()
        tracker_input = {name: val[:, :, -1:] if name.startswith("unknown_") else val
                         for name, val in example.items() if name != "unknown_id_labels"}
        tracker_input["unknown_times"] = torch.full_like(tracker_input["unknown_times"], 5)
        prediction_only = decode(tier1, torch_copy(tracker_input))
        bogus_supervision = torch_copy(tracker_input)
        bogus_supervision["s16_supervision"] = {"true_ids": torch.full_like(tracker_input["unknown_times"], 123456)}
        assert torch.equal(prediction_only, decode(tier1, bogus_supervision))
        assert bool(torch.isfinite(prediction_only).all())

    mask = example["unknown_masks"]
    ids = example["trajectory_id_labels"]
    close_boxes = torch.full_like(example["unknown_boxes"], 0.4)
    dropped, history_mask, edges = occlusion_choices(
        close_boxes, mask, ids, mask, ids, ids, torch.Generator().manual_seed(5),
    )
    assert dropped.any() and not dropped[:, :, 0].any()
    assert torch.equal(dropped, history_mask)
    assert torch.equal(edges.any(-1), dropped)
    assert not (edges & dropped[..., None, :]).any()
    result = {
        "status": "PASS", "shared_initial_parameter_sha256": sha,
        "disabled_decoder_max_difference": 0, "future_perturbation_max_past_difference": 0,
        "inference_annotation_payload_difference": 0, "dropped_fixture_detections": int(dropped.sum()),
        "protocol_sha256": sha256_file(PROTOCOL),
        "source_sha256": {file: sha256_file(Path(file)) for file in ("scripts/s16_c_core.py", "scripts/run_s16_c.py", "tests/test_s16_c.py")},
    }
    return result


def test_cpu_gate():
    run_acceptance()


if __name__ == "__main__":
    result = run_acceptance()
    if len(sys.argv) == 2:
        output = RUN_ROOT / "attempts" / sys.argv[1]
        output.mkdir(parents=True, exist_ok=False)
        json_dump(output / "summary.json", result)
    print(json.dumps(result))
