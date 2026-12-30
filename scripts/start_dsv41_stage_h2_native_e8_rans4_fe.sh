#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 15 (CA-25) DeepSeek-V4.1-Flash-1214-E8-RANS4 100% Native All-Quant Spine +
# Permanent On-Disk DS41EGR4 4-Lane E8-RANS4 Engram + Secondary TP3 Slice [226..231) +
# vMK E8-POVM Superposition Tree + M={1..8,16} HIP Graph Frontend Server (:8042)
# 5x MI50 (HIP_VISIBLE_DEVICES=1,2,3,0,4, 101+6sec+19+6 + 384/384 MTP native E8-RANS4) +
# 3x Blackhole P150A (warm @base=126, 100/L E8-Int4+Rank24, 11 hot L1 shards) +
# 20-core solo-physical AMD EPYC 7542 DDR4 AVX2 (152/L E8-RANS4, disjoint from P150A CCDs)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
E8_DIR="${DSV41_EXPERTS_E8_RANS4_DIR:-${HOME}/dsv41-1214-e8-rans4/layers}"
AQ_SPINE_DIR="${DSV41_ALL_QUANT_SPINE_DIR:-/data/dsv41-1214-e8-rans4/spine_all_quant}"
KV_DIR="${DSV41_KV_CACHE_DIR:-/dev/shm/dsv41_kv_cache}"

export HIP_VISIBLE_DEVICES=1,2,3,0,4
export DSV41_ROOT="$W11"
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export GPU_MAX_HW_QUEUES=8
export DSV41_ENCODER_WAVE="${DSV41_ENCODER_WAVE:-0}"
export DSV41_IK_USE_AABB="${DSV41_IK_USE_AABB:-1}"
export DSV41_IK_PILOT_PREFILL="${DSV41_IK_PILOT_PREFILL:-1}"
export DSV41_MAX_LINEAR_DRAFTS="${DSV41_MAX_LINEAR_DRAFTS:-7}"

mkdir -p "$KV_DIR"

PERM_ARGS=()
if [[ -f "$W11/router_perm.safetensors" ]]; then
  PERM_ARGS=(--router-perm "$W11/router_perm.safetensors")
fi

AQ_ARGS=()
if [[ -d "$AQ_SPINE_DIR/tp0" ]]; then
  if [[ -f "$AQ_SPINE_DIR/tp0/head_e8.safetensors" ]]; then
    DEF_SEC=6
  else
    DEF_SEC=5
  fi
  EFF_SEC="${DSV41_TP3_SEC_EXPERTS:-$DEF_SEC}"
  AQ_ARGS=(--all-quant-spine-dir "$AQ_SPINE_DIR" --pin-embed-ddr4 --tp3-secondary-experts "$EFF_SEC")
  DEF_DDR4=$((158 - EFF_SEC))
else
  DEF_DDR4=158
fi

exec taskset -c 4-24,26,28-31,36-56,58,60-63 "$W11/bin/dsv41_fe" \
  --host 127.0.0.1 \
  --port 8042 \
  --model-dir "$W11" \
  --experts-e8-rans4-dir "$E8_DIR" \
  --p150-shm /dsv41_p150_ipc \
  --model-id DeepSeek-V4.1-Flash-1214-E8-RANS4 \
  --max-kv 1048576 \
  --prefill-chunk 2048 \
  --ced-prefill-mode compact140 \
  --draft-cold-coalesce-thresh "${DSV41_DRAFT_COLD_COALESCE:-0.000}" \
  --nvme-kv-cache-dir "$KV_DIR" \
  --nvme-kv-cache-gb 48 \
  --tp3-experts 101 \
  --dev3-experts 19 \
  --dev4-experts "${DSV41_DEV4_EXPERTS:-6}" \
  --p150-experts 100 \
  --p150-decode-experts "${DSV41_P150_DECODE_EXPERTS:-100}" \
  --ddr4-experts "${DSV41_DDR4_EXPERTS:-$DEF_DDR4}" \
  --ddr4-threads "${DSV41_DDR4_THREADS:-20}" \
  --engram-mode "${DSV41_ENGRAM_MODE:-native_disk_e8_rans4}" \
  --max-batch-size "${DSV41_MAX_BATCH_SIZE:-8}" \
  --batch-microspec2 "${DSV41_BATCH_MICROSPEC2:-1}" \
  --dspark-tree16-max-ctx "${DSV41_TREE16_MAX_CTX:-1048576}" \
  --prefill-csr-grouped-gemm \
  --prefill-async-tail-dma \
  --prefill-solo-fastpath \
  --nvme-prefetch-workers 8 \
  --radix-slab-stager-dual-dma \
  --hip-graph-decode \
  --batch-microspec-m "${DSV41_BATCH_MICROSPEC_M:-16}" \
  "${AQ_ARGS[@]}" \
  "${PERM_ARGS[@]}" \
  "$@"
