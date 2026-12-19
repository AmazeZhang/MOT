# S52 主张边界

- **D 裁决:** `{'reference': 'HYBRID', 'passed': False}`
- **P 裁决:** `{'PLAIN': True, 'HYBRID': True}`
- **F 裁决:** `NOT_RUN / GATE_STOP`
- 框外几何选格仅检验基于边界框几何的外侧池化是否改善因果关联，不将框外等同于未遮挡区域。
- `motion_dev8` 与 DanceTrack `val25` 均曾用于前序开发；三种子均值仅描述波动，不作参数显著性检验或 `test35`/SOTA 主张。
