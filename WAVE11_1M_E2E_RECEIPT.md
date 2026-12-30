# Wave 11 (`SB-M5-P3-224G`) — 1,048,576-Token (`1M`) End-to-End Silicon Verification Receipt

- **Model**: `DeepSeek-V4.1-Flash-1214` (`100%` `WHT128-HLUT4`, `15,744 / 15,744` routed experts, `0` `HLUT2`/`HLUT3`)
- **Runtime Topology**: `5x AMD Instinct MI50 (128 GiB HBM2: 105/L TP3 + 21/L dev3 + 10/L dev4 + 384/384 DSpark MTP)` + `3x Tenstorrent Blackhole P150A (96 GiB GDDR6, 1x3 FABRIC_1D_RING TP3, 130/L HLUT4, 12 hot L1 shards + L1 partials = 340.14 MiB agg L1, HiFi2+FP32acc SwiGLU10)` + `26-core AMD EPYC 7542 DDR4 AnonHugePages (118/L HLUT4 + 189.1 GiB Lossless Engram)` + `Dsv41VitEngine (tp=2)`
- **Active Router Permutation**: `router_perm.safetensors`
- **Context Ceiling (`max_seq_len`)**: `1,048,576` tokens (`8,192` x `128`-token Radix/NVMe blocks)
- **Total E2E Gate Wall Time**: `167.87 s`

## 1. Simultaneous 1M VRAM Headroom & 64-Bit Pointer Audit

| Rank | Device Role | Free HBM2 (`MiB`) | Total HBM2 (`MiB`) | Headroom Gate | `uint64_t` Pointer Audit |
| :--- | :--- | ---: | ---: | :---: | :---: |
| `tp=0` | `TP3 Backbone (105/L HLUT4)` | `1630.00` | `32752.00` | `PASS` | `PASS` |
| `tp=1` | `TP3 Backbone (105/L HLUT4)` | `1630.00` | `32752.00` | `PASS` | `PASS` |
| `tp=2` | `TP3 Backbone (105/L HLUT4) + Dsv41VitEngine` | `2054.00` | `32752.00` | `PASS` | `PASS` |
| `dev3` (`c9:00.0`) | `Unsharded Backbone (21/L = 840 HLUT4)` | `1148.00` | `16368.00` | `PASS` | `PASS` |
| `dev4` (`04:00.0`) | `Unsharded DSpark MTP (384/384) + Backbone (10/L = 400 HLUT4) + Wayland` | `1766.00` | `16368.00` | `PASS` | `PASS` |

## 2. Double-Buffered Prefill Engram Overlap & 1M HSI / CSA2 Numerical Stability

- **`M = 512` Deterministic Repeatability (Run1 vs Run2)**: `cos = 1.000000000`, `max_abs_diff = 0.000e+00` (`PASS`)
- **`M = 512` Prefill Double-Buffered Engram Parity & Wait**: `cos = 1.000000000`, `max_abs_diff = 0.000e+00` (`PASS`), `wait = 0.0013 ms/chunk` (`PASS`)
- **`M = 4096` Superchunk Prefill + P150A `1x3` `x16` Relay Wait**: `0.0027 ms/superchunk` (`PASS`)
- **`M = 2048` Cold `0%`-Cache `CED` GPU Prefill**: `811.03 tok/s` (`2525.18 ms` for `2,048` fresh tokens)
- **1M Chunked Prefill (`[1,046,528 .. 1,048,543]`, `2,016` tokens)**: `7704.28 ms`, `int32_overflow_free = true`, `nonfinite_count = 0`
- **1M `HSI` `v_dot2_f32_f16` vs `FP32` Top-64 Overlap (`8,192` blocks)**: `100.000%` (`>= 99.8%` gate)
- **`IkSubAabb128` + `TP3` `T_comp/3` Exact Set-Equality & Skip Rates**: `128K=PASS`, `1M=PASS` | `skip_pct = [L2: 0.00%, L8: 0.00%, L14: 0.00%, L20: 0.00%]`
- **Planted Needle Retrieval Across 1M Span**: `pos=128 (blk 1): HIT`, `pos=524,288 (blk 4096): HIT`, `pos=900,000 (blk 7031): HIT`
- **1M Tiered `CSA2` `v_dot2_f32_f16` vs `FP32` Output Parity**: `cosine = 1.00000000`, `max_abs_diff = 0.000e+00`
- **Native `DeepSeek-ViT` `266`-Tensor `32L` + `Aligner` `BF16` Forward Parity**: `gpu_vs_fp32_cos = 0.99962383`, `max_abs_diff = 2.588e-02`, `repeat_cos = 1.00000000`, `encode = 528.87 ms` (`PASS`)

## 3. 32-Burst Decode Across `1,048,544 -> 1,048,575` (`1M - 1`)

- **Completed Bursts**: `32` | **Final Verified Position**: `1048575` (`1,048,575 == 1M - 1`) | **Total Emitted**: `142` tokens
- **Mean Burst Wall Time**: `122.04 ms/step` | **Aggregate 1M Throughput**: `36.36 tok/s`
- **Mean 1M Per-Stage Breakdown (`ms/burst`)**: `attn=25.20`, `hsi_gpu=5.52`, `hsi_cpu=0.98`, `moe=25.80`, `p150w=22.47`, `d34w=0.62`, `ddr4w=22.17`, `ar=6.86`, `dsp=7.99`, `smp=0.40`, `egw=0.00`

## 4. 1M Pure-Block NVMe `.kvblk` Cold Hydration & `Encoder SWA` Replay

- **Flushed Boundary + Tail Blocks**: `13`
- **On-Disk `.kvblk` Footprint**: `114560 B/block` (`890 B/tok`), `0 B` disk SWA
- **Cold NVMe Hydration + Hardware `CRC32C` (`DSV41KV2` `128 B` Header + Cross-Ontology Isolation)**: `PASS` (`5.07 ms`)
- **`128`-Token `Encoder SWA Bounded Replay`**: `swa_replay_tokens = 128`, `enc_cos = 1.00000000` (`max_abs = 0.000e+00`)
- **`40L` Decoder Continuation Parity Post-Hydration**: `dec_cos = 1.00000000` (`max_abs = 0.000e+00`)
