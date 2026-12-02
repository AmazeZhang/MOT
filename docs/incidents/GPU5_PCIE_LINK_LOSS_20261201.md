# GPU5 PCIe link-loss incident · 2026-12-01

Status: **physical GPU5 quarantined; no GPU execution authorized pending explicit user approval**.

## Scope and initiating workload

The incident occurred during the S16 Stage A engineering throughput probe, not during a research comparison. The only CUDA workload newly launched for S16 was:

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
TORCH_HOME=/media/imc/data/mot-data/cache/torch \
/media/imc/data/mot-data/envs/s01-motip/bin/accelerate launch \
  --multi_gpu --num_processes 7 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29516 \
  scripts/run_s16_stage_a.py benchmark --steps 100
```

The command exercised physical GPUs 1–7 and did not expose physical GPU0. The process printed a nominal successful completion after about `171.566 s`, but the kernel fault occurred at the completion boundary; therefore the throughput projection is **hardware-contaminated and invalid for planning or scientific use**. No S16 B1, B2, C, D, or E research stage started.

Before this command, S16 work consisted of `git pull --ff-only`, source/data inspection, GPU inventory reads, download and CPU inspection of the official COCO Deformable-DETR checkpoint, creation of the external clean split symlink tree, CPU compilation/tests, and a CPU-only source audit. A read-only `nvidia-smi` utilization snapshot was also taken during the probe. It observed approximately `18,075 MiB` on physical GPU5; physical GPU2 was higher at approximately `23,801 MiB`. No CUDA OOM was logged.

## Kernel evidence and ordering

At `2026-12-01 21:11:54 +08:00`, the previous boot journal recorded this order:

1. `pcieport 0000:99:02.0: pciehp: Slot(106): Link Down`
2. `pcieport 0000:99:02.0: pciehp: Slot(106): Card not present`
3. `NVRM: GPU at PCI:0000:9c:00: GPU-b3f1c540-db26-201e-9276-d21c2f84301c`
4. `NVRM: Xid (PCI:0000:9c:00): 79, GPU has fallen off the bus`
5. All eight NVIDIA devices then received `Xid 154`, with recovery action `Node Reboot Required`.

The current `/proc/driver/nvidia/gpus/*/information` mapping identifies PCI `0000:9c:00.0`, UUID `GPU-b3f1c540-db26-201e-9276-d21c2f84301c`, device minor `5` as physical GPU5. Starting at `21:12:00`, `nvidia-modeset: ERROR: GPU:5: Error while waiting for GPU progress` repeated every five seconds. The previous boot contained `14,075` such modeset lines through `2026-12-02 16:45:09`, after which the node rebooted at about `16:50`.

The modeset line is a downstream symptom. The first decisive fault is the PCIe hotplug `Link Down / Card not present` followed by Xid 79. No earlier Xid or modeset error was found in that boot before `21:11:54`. The inspected crash window contained no CUDA OOM, thermal shutdown, MCE, or preceding AER message that identifies a more specific cause.

## Interpretation boundary

- **High-confidence proximate cause:** physical GPU5 became inaccessible over PCIe and initiated the node-wide NVIDIA recovery state.
- **Plausible ultimate causes, not distinguished by current evidence:** GPU5 hardware, its slot/riser/PCIe switch path, cabling or power delivery, a multi-GPU power transient, or a driver defect.
- **Not supported:** attributing the incident to GPU5 VRAM exhaustion, treating the subsequent modeset spam as the initiating error, or claiming that the other seven GPUs independently failed.
- The seven-GPU load likely acted as a trigger or stressor, but one incident does not establish whether the workload caused the fault or exposed a pre-existing marginal hardware/power/link condition.

NVIDIA's Xid catalog defines Xid 79 as the driver finding the GPU inaccessible over its PCI Express connection and notes PCIe-link hardware, GPU hardware, and driver causes. The local `Link Down / Card not present` messages make the link/power/hardware path the leading operational hypothesis, without proving which component failed.

## Quarantine and resumption rule

- Physical GPUs 0 and 5 are forbidden. Temporary CUDA allowlist: physical GPUs `1,2,3,4,6,7` only.
- Application-level quarantine uses `CUDA_VISIBLE_DEVICES=1,2,3,4,6,7`; this prevents compute use but does not electrically or driver-level isolate GPU5. BIOS/BMC, physical removal, slot/riser, and power inspection remain administrator responsibilities.
- Do not run a CUDA health probe merely to test GPU5. Do not use or reset GPU5 from this project.
- S16 may resume only after explicit user approval of the v2 protocol. The first authorized CUDA action must be the bounded six-GPU smoke gate, followed by a fresh six-GPU throughput lock only if the smoke passes.
- Any recurrence of Xid, PCIe link loss, card disappearance, or node recovery requirement stops all S16 GPU work. Preserve the failed attempt and return to the user; do not retry automatically.

## Evidence not collected

No pre-reboot `nvidia-bug-report.sh`, BMC/SEL export, rail-level power telemetry, per-card power/temperature trace, riser/switch diagnostic, or physical inspection was available. After reboot, `/media/imc/data` was not mounted during the read-only analysis and was deliberately not mounted, so the external S16 attempt files were not re-opened. This note is based on the prior command transcript, repository timestamps, `/proc` PCI/UUID mapping, and the persistent previous-boot journal.
