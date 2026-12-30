# Track 2 Cloud TPU Trillium `v6e` Pallas Mosaic & 3-Click Colab Specification (`CA-21E`)

## 1. 1:1 Track 2 Repository Matrix (`4` New Clean `-e8-rans*-tpu` Repositories)
1. `bespokeontology/dsv41-flash-1214-e8-rans4-tpu` -> binds `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` (`4.204927 bpw` `finetune`), `notebooks/dsv41_1214_e8_rans4_tpu_colab.ipynb`.
2. `bespokeontology/dsv41-flash-1214-e8-rans3-tpu` -> binds `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` (`3.117710 bpw` `quantized`), `notebooks/dsv41_1214_e8_rans3_tpu_colab.ipynb`.
3. `bespokeontology/embeddinggemma-biomed-e8-rans-tpu` -> binds `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS{4,3}` (`HAI-DEF`, `HAI_DEF_TERMS.md`), `notebooks/embeddinggemma_biomed_e8_rans_tpu_colab.ipynb`.
4. `bespokeontology/cellgemma-e4b-e8-rans-tpu` -> binds `kapitoshkina-ai/CellGemma-E4B-E8-RANS{4,3}` (`All-HBM < 10.5 GiB` on free Colab `v5e-1` & `v6e-1`), `notebooks/cellgemma_e4b_e8_rans_tpu_colab.ipynb`.

## 2. Trillium `v6e` Wave 13 (`v2.1.0`) Hardware Residency Breakthroughs
- **`dsv41-flash-1214-e8-rans3-tpu` on Single-Host `TPU v6e-8` (`250.0 GiB` HBM + `1,440 GB` DDR5)**:
  - `15,744 / 15,744` (`100%`) `E8-RANS3` routed experts = **`202.23 GiB`** + `15.12 GiB` lossless `BF16/FP32` `CED` spine & `DeepSeek-ViT` + `2.79 GiB` `1M` `B=8` `Box3D` `CSA2` KV = **`220.14 / 250.00 GiB` HBM (`+29.86 GiB` free HBM, `0` DDR5 tail-expert spills)**.
  - Host DDR5 `/dev/shm` `HugePages` holds `100%` of `280 B/row tier1_e8_hifi8` `Engram-E8-HiFi8` (`103.26 GiB` vs. `188.83 GiB` in Wave 11), gathered asynchronously across `360` AVX-512 vCPUs (`< 12 microsec` ahead of Layers `1` and `14`).
- **`dsv41-flash-1214-e8-rans4-tpu` on `TPU v6e-8` (`250.0 GiB` HBM) & `TPU v6e-16` (`500.0 GiB` HBM)**:
  - `v6e-8`: `218.60 / 250.00 GiB` HBM (`TP8` spine/ViT `15.12 GiB` + `384/384` `DSpark` `6.65 GiB` + top `280/384` = `11,200` hot `E8-RANS4` experts `194.04 GiB` + `2.79 GiB` `B=8` `1M` KV) + `175.31 GiB` DDR5 (`4,160` tail experts `72.05 GiB` + `103.26 GiB` `Engram-E8-HiFi8`).
  - `v6e-16`: **`393.91 / 500.00 GiB` `100%` All-HBM** (`15,744` `E8-RANS4` experts + `16`-way sharded `Engram-E8-HiFi8` + spine/ViT + `1M` `B=8` KV, `0 B` host DRAM traffic).
- **Zero-Provenance 3-Click Colab (`v6e-1`, `$0.00` Extra on Included AI Pro/Ultra Quota)**:
  - Emits clean `nbformat 4.5` JSON with `0` `provenance`, `0` `authorship_tag`, `0` `/drive/` paths, `LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65536"`, `128 MiB` `VMEM` shared `32`-symbol `E8` coset LUT + `rANS64` unpack into `256x256` `MXU` `FP32` accumulators, `B=4..8` `Box3D` scheduler, and `.kvblk v3` (`KVBLKV03`) `KDL` `EST` verification.
