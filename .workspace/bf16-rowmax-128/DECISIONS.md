# Decisions — bf16-rowmax-128

| ID | 日期 | 决定 | 来源/范围 |
| --- | --- | --- | --- |
| D-01 | 2026-12-11 | 在 `fp16opt` 分支直接工作，不另建 worktree | 用户明确指令；仅本项目 |
| D-02 | 2026-12-11 | 本期只优化 fused row-max kernel，保持单 launch 与既有 API | 用户目标 + 现有实现 |
| D-03 | 2026-12-11 | 不 commit/push/PR | 未授权 |
| D-04 | 2026-12-11 | 优先尝试行独占（去 atomic）+ 跨 N 本地累加，而非两阶段 kernel | 瓶颈归因：小事务/atomic 主导 |
