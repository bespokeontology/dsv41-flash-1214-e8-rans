#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 12 Stage H2 DeepSeek-V4.1-Flash-1214-E8-RANS4 100% Native Zero-HLUT4 Frontend Server Launcher (:8042)
# 5x MI50 (HIP_VISIBLE_DEVICES=1,2,3,0,4, 101+19+9 + 384/384 MTP native rANS64+E8 + zero-copy Gen4 SDMA cold prefill) +
# 3x Blackhole P150A (100/L native 4-bit E8-Int4+Rank24, 8 hot L1 shards) +
# 26-core AMD EPYC 7542 DDR4 AVX2 (155/L branchless rANS64+E8 in 2 MiB AnonHugePages)
# Full 4-bit native E8-RANS4 across all 15,744 experts (hlut4=0, wht128=0) + 48 GiB .kvblk cache!
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
E8_DIR="${DSV41_EXPERTS_E8_RANS4_DIR:-${HOME}/dsv41-1214-e8-rans4/layers}"
KV_DIR="${DSV41_KV_CACHE_DIR:-/dev/shm/dsv41_kv_cache}"

export HIP_VISIBLE_DEVICES=1,2,3,0,4
export DSV41_ROOT="$W11"
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export GPU_MAX_HW_QUEUES=8

mkdir -p "$KV_DIR"

PERM_ARGS=()
if [[ -f "$W11/router_perm.safetensors" ]]; then
  PERM_ARGS=(--router-perm "$W11/router_perm.safetensors")
fi

exec taskset -c 3-24,26-31,35-56,58-63 "$W11/bin/dsv41_fe" \
  --host 127.0.0.1 \
  --port 8042 \
  --model-dir "$W11" \
  --experts-e8-rans4-dir "$E8_DIR" \
  --p150-shm /dsv41_p150_ipc \
  --model-id DeepSeek-V4.1-Flash-1214-E8-RANS4 \
  --max-kv 1048576 \
  --prefill-chunk 2048 \
  --ced-prefill-mode compact140 \
  --draft-cold-coalesce-thresh 0.030 \
  --nvme-kv-cache-dir "$KV_DIR" \
  --nvme-kv-cache-gb 48 \
  --tp3-experts 101 \
  --dev3-experts 19 \
  --dev4-experts 9 \
  --p150-experts 100 \
  --ddr4-experts 155 \
  --ddr4-threads 26 \
  "${PERM_ARGS[@]}" \
  "$@"
