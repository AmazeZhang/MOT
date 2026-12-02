from pathlib import Path
import importlib.util
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_s16_stage_a", ROOT / "scripts/run_s16_stage_a.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_gpu_policy_excludes_zero_and_quarantined_five():
    assert MODULE.PHYSICAL_GPUS == [1, 2, 3, 4, 6, 7]
    assert MODULE.FORBIDDEN_PHYSICAL_GPUS == [0, 5]
    assert not set(MODULE.PHYSICAL_GPUS) & set(MODULE.FORBIDDEN_PHYSICAL_GPUS)
    assert sorted(MODULE.GPU_UUIDS) == MODULE.PHYSICAL_GPUS


def test_gpu_execution_is_authorized_after_user_approval():
    assert MODULE.GPU_EXECUTION_PAUSED is False
    assert MODULE.GPU_APPROVAL_AT == "2026-12-02T17:40:47+08:00"


def test_six_gpu_uuid_and_pci_mapping_is_complete_and_ordered():
    assert list(MODULE.GPU_UUIDS) == MODULE.PHYSICAL_GPUS
    assert list(MODULE.GPU_PCI_BUS_IDS) == MODULE.PHYSICAL_GPUS
    assert MODULE.GPU_UUID_VISIBILITY.split(",") == [MODULE.GPU_UUIDS[index] for index in MODULE.PHYSICAL_GPUS]
    assert MODULE.QUARANTINED_GPU5["physical_index"] == 5
    assert MODULE.QUARANTINED_GPU5["uuid"] not in MODULE.GPU_UUID_VISIBILITY


def test_frozen_asset_hashes_are_distinct():
    assert MODULE.EXPECTED_COCO_SHA != MODULE.EXPECTED_OFFICIAL_SHA
    assert len(MODULE.EXPECTED_COCO_SHA) == 64
    assert len(MODULE.EXPECTED_OFFICIAL_SHA) == 64


def test_sequence_inventory_expected_counts():
    if not MODULE.DATA_ROOT.exists():
        pytest.skip("external data disk is not mounted; do not mount it as a unit-test side effect")
    expected = {"train": (32, 34231), "dev8": (8, 7565), "val": (25, 25508)}
    for split, pair in expected.items():
        value = MODULE.sequence_inventory(split)
        assert (value["sequence_count"], value["frame_count"]) == pair
