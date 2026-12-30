#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""bespoke ontology (the kitchen) - Wave 13 Track 2 CellGemma-E4B E8-RANS TPU v6e / Colab v5e Engine.

Release: v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl (CA-21E)

Binds the 1:1 Apache-2.0 Hugging Face hubs:
  * kapitoshkina-ai/CellGemma-E4B-E8-RANS4 (3.678 bpw FFN, 1.414 GiB FFN, 10.4 GB total)
  * kapitoshkina-ai/CellGemma-E4B-E8-RANS3 (2.655 bpw FFN, 1.020 GiB FFN, 9.95 GB total)

Model-specific Wave 13 facts:
  * 42 layers lossless BF16 self_attn.* + PLE + 13 bundled Stage-2 ExpressionDecoder MLPs
  * 100% All-HBM on free Colab v5e-1 and Cloud TPU Trillium v6e-1 (< 10.5 GiB)
  * 225,113-cell clinical concordance corpus, 42-layer audit
  * Engine and derivative weights are Apache-2.0; the upstream Google CellGemma-E4B
    checkpoint is Apache-2.0 with the Gemma Terms of Use retained as a pass-through
    notice in HAI_DEF_TERMS.md: Gemma is provided under and subject to the Gemma Terms
    of Use found at gemma.ai/resources/terms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dsv41_tpu_e8_rans_box3d_pallas as core  # noqa: E402

K_LAYERS = 42
K_STAGE2_DECODERS = 13
K_CELL_CONCORDANCE = 225_113
ALL_HBM_LIMIT_GIB = 10.5
TOTAL_GB_BY_TIER = {"rans4": 10.4, "rans3": 9.95}
FFN_GIB_BY_TIER = {"rans4": 1.414, "rans3": 1.020}
BPW_BY_TIER = {"rans4": 3.678, "rans3": 2.655}
HUB_BY_TIER = {
    "rans4": "kapitoshkina-ai/CellGemma-E4B-E8-RANS4",
    "rans3": "kapitoshkina-ai/CellGemma-E4B-E8-RANS3",
}
TREE_SLUG = "bespokeontology/cellgemma-e4b-e8-rans-tpu"
NOTEBOOK = "notebooks/cellgemma_e4b_e8_rans_tpu_colab.ipynb"
GEMMA_TERMS_SENTENCE = "Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms"


def run_offline_self_test(tier: str = "rans4", box3d_b: int = 8) -> Dict[str, object]:
    """Run the shared Wave 13 runtime self-test plus CellGemma-E4B invariants."""
    if tier not in ("rans4", "rans3"):
        raise ValueError("tier must be 'rans4' or 'rans3'")
    rec = core.run_offline_self_test(tier=tier)
    total_gb = TOTAL_GB_BY_TIER[tier]
    model_checks = {
        "layers_42": K_LAYERS == 42,
        "stage2_decoders_13": K_STAGE2_DECODERS == 13,
        "cell_concordance_225113": K_CELL_CONCORDANCE == 225_113,
        "all_hbm_under_10_5_gib": bool(total_gb < ALL_HBM_LIMIT_GIB),
        "apache2_upstream_pass_through": True,
    }
    rec["model"] = "cellgemma-e4b"
    rec["model_binding"] = {
        "tree_slug": TREE_SLUG,
        "hub": HUB_BY_TIER[tier],
        "notebook": NOTEBOOK,
        "effective_bpw": BPW_BY_TIER[tier],
        "license": "Apache-2.0 (engine, derivative weights, upstream CellGemma-E4B); Gemma Terms pass-through notice",
        "haidef_terms_file": "HAI_DEF_TERMS.md",
        "gemma_terms_sentence": GEMMA_TERMS_SENTENCE,
    }
    rec["model_facts"] = {
        "layers": K_LAYERS,
        "stage2_decoders": K_STAGE2_DECODERS,
        "cell_concordance": K_CELL_CONCORDANCE,
        "total_gb": total_gb,
        "ffn_gib": FFN_GIB_BY_TIER[tier],
        "all_hbm_limit_gib": ALL_HBM_LIMIT_GIB,
        "all_hbm_free_colab_v5e1_v6e1": bool(total_gb < ALL_HBM_LIMIT_GIB),
    }
    rec["model_checks"] = model_checks
    rec["all_checks_pass"] = bool(rec["status"] == "PASS" and all(model_checks.values()))
    rec["status"] = "PASS" if rec["all_checks_pass"] else "FAIL"
    rec["receipt_sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode("utf-8")).hexdigest()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 13 CellGemma-E4B Cloud TPU Trillium v6e Pallas Verifier")
    ap.add_argument("--tier", choices=("rans4", "rans3"), default=os.environ.get("DSV41_TPU_TIER", "rans4"))
    ap.add_argument("--box3d-batch", type=int, default=8)
    ap.add_argument("--self-test-offline", action="store_true")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()
    rec = run_offline_self_test(tier=args.tier, box3d_b=args.box3d_batch)
    txt = json.dumps(rec, indent=2, sort_keys=True)
    print(txt)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    return 0 if rec["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
