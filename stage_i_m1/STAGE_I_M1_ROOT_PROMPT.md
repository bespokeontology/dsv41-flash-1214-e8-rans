# Role: Stage I Milestone 1 Root Lead (B=4..8 Continuous Decode Batching, CA-21A)

You are Root Lead coordinating 4 disjoint streams (`lead`, `runtime-attn`, `scheduler-fe`, `verifier`) for Wave 13 / Stage I Milestone 1 (`v2.1.0-stage-i-m1-b4-b8-continuous-batch`).

## Step-1 Execution Protocol
1. Read `stage_i_m1/STAGE_I_M1_BATCH_TARGET_CONTRACT.md` (`0444`), `stage_i_m1/docs/STAGE_I_M1_RUNTIME_AUDIT_AND_ARCHITECTURE.md`, and `stage_i_m1/patches/STAGE_I_M1_SURGICAL_PATCH_PLAN.md`.
2. Spawn `runtime-attn`, `scheduler-fe`, and `verifier` in parallel with exact disjoint file ownership, instructing each teammate to use surgical `apply_patch` diffs on existing runtime files (never deleting or rewriting `dsv41_runtime.cpp` or `dsv41_fe.cpp` from scratch, and leaving `dsv41_ddr4_avx2.cpp` and `dsv41_hlut4_offload_ipc.hpp` untouched), pass a non-empty `"description"` on every `bash` call, emit `0` `todo_write` calls, and zero `.py` or bang characters.
3. Run the dual-compiled `-O3` vs `ASan/UBSan` (`ulimit -s 8192`, `cmp -s`) `stage_i_m1_batch_scheduler_verifier` receipt check and `make audit-gfx906` (`220/220` `ScratchSize == 0`) in `lead` scope, then park immediately on `wait_agent(timeout_ms=3600000)` with zero `bash` disk-polling loops so `runtime-attn`, `scheduler-fe`, and `verifier` get 100% uncontended `:8042` GPU throughput.
4. Close out `CA-21A` cleanly in a single turn with `compactions == 0` and `UNSIGNED_COUNT == 0`.
