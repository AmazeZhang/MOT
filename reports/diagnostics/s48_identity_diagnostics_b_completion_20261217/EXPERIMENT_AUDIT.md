# S48 B 完整性记录

确定性核验覆盖 448 个父预测、缓存和账本，复用的两张表逐字节一致。B 重新核对 24 个逐臂逐段 CLEAR 切换计数，导出 24 份原 ID 双向映射。确认 32 对四格边际、一致率分母、2,585 个时长记录及 28 个案例的选择键。保留官方原分数，未进行新的正式评测。

[核验记录](checks.json) · [B 运行锁](evidence/b_lock.json) · [尝试](evidence/attempt.json)

独立上下文 Codex 审阅为 `WARN`，`same-family / provisional`。GT、配对分母、切换计数、输出覆盖和执行边界均通过。审阅指出回传与复算源码未列入 B 开始前的执行锁。现已补存源码和 SHA-256，锁定时间为回传阶段，保留这一追溯限制。 [机器可读审计](EXPERIMENT_AUDIT.json) · [回传源码快照](evidence/reporting_source_lock.json) · [检测缓存复核](evidence/postrun_input_verification.json)
