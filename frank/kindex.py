"""KIndex / KaiBrix Pareto Frontier & Rate-Distortion Estimator for Frank (FRK1).

Loads the KIndex benchmark snapshot (`kindex_bootstrap.json`, with embedded
Pareto anchor fallback for offline/CI execution), extracts exact Pareto frontiers
for the 4 target models:
  - `qwen4-35b-a3b`
  - `glimmer-1.5-30b`
  - `inkling-2-mini`
  - `mistral-5-nano`
and fits a Fritsch-Carlson monotone PCHIP size-to-score curve combined with an
asymptotic `(kl_mnat, delta_ppl_pct)` distortion model to predict KaiBrix scores
and uncertainty bounds `[est_lo, est_hi]`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_KINDEX_SNAPSHOT_PATH = Path(
    "/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/scratch/kindex_bootstrap.json"
)

TARGET_MODEL_SLUGS: Tuple[str, ...] = (
    "qwen4-35b-a3b",
    "glimmer-1.5-30b",
    "inkling-2-mini",
    "mistral-5-nano",
)

MODEL_SLUG_ALIASES: Dict[str, str] = {
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen/qwen4-35b-a3b": "qwen4-35b-a3b",
    "glimmer-1.5-30b": "glimmer-1.5-30b",
    "muse-glimmer-1.5-30b": "glimmer-1.5-30b",
    "muse-glimmer-30b": "glimmer-1.5-30b",
    "meta-models/muse-glimmer-1.5-30b": "glimmer-1.5-30b",
    "inkling-2-mini": "inkling-2-mini",
    "thinkingmachines/inkling-2-mini": "inkling-2-mini",
    "mistral-5-nano": "mistral-5-nano",
    "nemochonk-nano-95b-a7b-preview": "mistral-5-nano",
    "mistralai/nemochonk-nano-95b-a7b-preview": "mistral-5-nano",
}

# Exact model metadata reconciled against kindex_bootstrap.json & model configs
MODEL_REFERENCE_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen4-35b-a3b": {
        "display_name": "Qwen4-35B-A3B",
        "reference_repo": "Qwen/Qwen4-35B-A3B",
        "default_kv": "BF16",
        "bf16_no_emb_gb": 70.91,
        "bf16_w_emb_gb": 71.93,
        "gb_per_bpw": 70.91 / 16.0,
        "score_ceiling": 97.5,
    },
    "glimmer-1.5-30b": {
        "display_name": "Muse-Glimmer-1.5-30B",
        "reference_repo": "meta-models/Muse-Glimmer-1.5-30B",
        "default_kv": "BF16",
        "bf16_no_emb_gb": 56.86,
        "bf16_w_emb_gb": 59.55,
        "gb_per_bpw": 56.86 / 16.0,
        "score_ceiling": 99.8,
    },
    "inkling-2-mini": {
        "display_name": "Inkling-2-Mini",
        "reference_repo": "thinkingmachines/Inkling-2-Mini",
        "default_kv": "BF16",
        "bf16_no_emb_gb": 52.96,
        "bf16_w_emb_gb": 54.00,
        "gb_per_bpw": 3.310,
        "score_ceiling": 98.4,
    },
    "mistral-5-nano": {
        "display_name": "Mistral 5 Nano",
        "reference_repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "default_kv": "FP8-MLA",
        "bf16_no_emb_gb": 191.20,
        "bf16_w_emb_gb": 192.80,
        "gb_per_bpw": 11.950,
        "score_ceiling": 99.2,
    },
}

# Packaged Pareto anchor snapshot fallback when external kindex_bootstrap.json is absent
_EMBEDDED_PARETO_SNAPSHOT: Dict[str, List[Dict[str, Any]]] = {
    "qwen4-35b-a3b": [
        {"key": "fitq2-1.75bpw", "quant": "FITQ2 1.75bpw", "label": "FITQ2 1.75bpw", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 7.89, "w_emb": 8.40, "score": 31.5, "ci_lo": 29.8, "ci_hi": 33.2},
        {"key": "chimachima-iq2_xxs", "quant": "kaitchup-chimachima-kaiptq-iq2_xxs", "label": "kaiPTQ IQ2_XXS", "format": "gguf-itq", "family": "gguf", "kv": "BF16", "no_emb": 7.97, "w_emb": 8.99, "score": 36.3, "ci_lo": 34.6, "ci_hi": 38.0},
        {"key": "chimachima-iq2_xs", "quant": "kaitchup-chimachima-kaiptq-iq2_xs", "label": "kaiPTQ IQ2_XS", "format": "gguf-itq", "family": "gguf", "kv": "BF16", "no_emb": 9.97, "w_emb": 10.99, "score": 55.9, "ci_lo": 54.1, "ci_hi": 57.7},
        {"key": "exl3-v3-12gb", "quant": "EXL3-v3-12GB", "label": "EXL3-v3-12GB", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 10.26, "w_emb": 11.28, "score": 59.1, "ci_lo": 57.4, "ci_hi": 60.8},
        {"key": "chimachima-q2_k_s", "quant": "kaitchup-chimachima-kaiptq-q2_k_s", "label": "kaiPTQ Q2_K_S", "format": "gguf-itq", "family": "gguf", "kv": "BF16", "no_emb": 11.97, "w_emb": 12.99, "score": 71.2, "ci_lo": 69.5, "ci_hi": 72.9},
        {"key": "exlr8-bit245-k4d", "quant": "EXLR8 bit245-k4d", "label": "EXLR8 bit245-k4d", "format": "exlr8", "family": "exl3", "kv": "BF16", "no_emb": 12.15, "w_emb": 13.17, "score": 71.8, "ci_lo": 70.1, "ci_hi": 73.5},
        {"key": "fitq2-2.75bpw", "quant": "FITQ2 2.75bpw", "label": "FITQ2 2.75bpw", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 12.21, "w_emb": 12.71, "score": 78.6, "ci_lo": 77.0, "ci_hi": 80.2},
        {"key": "basalt-stq-2.75bpw", "quant": "STQ-Basalt-2.75bpw", "label": "STQ-Basalt 2.75bpw", "format": "basalt-stq", "family": "stq", "kv": "BF16", "no_emb": 13.64, "w_emb": 14.18, "score": 81.1, "ci_lo": 79.6, "ci_hi": 82.6},
        {"key": "sushi-stq-3bpw", "quant": "Sushi-STQ-3bpw", "label": "Sushi-STQ 3bpw", "format": "sushi-stq", "family": "stq", "kv": "BF16", "no_emb": 14.12, "w_emb": 14.66, "score": 82.1, "ci_lo": 80.6, "ci_hi": 83.6},
        {"key": "fitq2-k3-cal-v5", "quant": "FITQ2 K3-cal-v5", "label": "FITQ2 K3-cal-v5", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 14.44, "w_emb": 15.46, "score": 87.9, "ci_lo": 86.4, "ci_hi": 89.2},
        {"key": "exl3-kfc-3.50bpw", "quant": "EXL3-KFC-3.50bpw", "label": "EXL3-KFC 3.50bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 15.95, "w_emb": 16.97, "score": 89.9, "ci_lo": 88.5, "ci_hi": 91.1},
        {"key": "fitq2-3.75bpw", "quant": "FITQ2 3.75bpw", "label": "FITQ2 3.75bpw", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 16.52, "w_emb": 17.03, "score": 90.2, "ci_lo": 88.8, "ci_hi": 91.4},
        {"key": "chimachima-q3_k_s", "quant": "kaitchup-chimachima-kaiptq-q3_k_s-v4d", "label": "kaiPTQ Q3_K_S", "format": "gguf-itq", "family": "gguf", "kv": "BF16", "no_emb": 16.81, "w_emb": 17.83, "score": 90.8, "ci_lo": 89.5, "ci_hi": 92.0},
        {"key": "fitq-4.00bpw", "quant": "FITQ-4.00bpw", "label": "FITQ 4.00bpw", "format": "fitq", "family": "stq", "kv": "BF16", "no_emb": 17.73, "w_emb": 18.24, "score": 93.5, "ci_lo": 92.2, "ci_hi": 94.6},
        {"key": "exl3-4.17bpw", "quant": "EXL3-4.17bpw", "label": "EXL3 4.17bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 18.78, "w_emb": 19.17, "score": 94.0, "ci_lo": 92.8, "ci_hi": 95.0},
        {"key": "exlr8-k4", "quant": "EXLR8 K4", "label": "EXLR8 K4", "format": "exlr8", "family": "exl3", "kv": "BF16", "no_emb": 19.07, "w_emb": 20.08, "score": 94.3, "ci_lo": 93.1, "ci_hi": 95.3},
        {"key": "fitq2-4.5bpw", "quant": "FITQ2 4.5bpw", "label": "FITQ2 4.5bpw", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 19.71, "w_emb": 20.22, "score": 95.0, "ci_lo": 93.9, "ci_hi": 95.9},
        {"key": "exl3-5.13bpw", "quant": "EXL3-5.13bpw", "label": "EXL3 5.13bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 22.87, "w_emb": 23.26, "score": 96.1, "ci_lo": 95.2, "ci_hi": 96.8},
        {"key": "fitq2-5.7bpw", "quant": "FITQ2 5.7bpw", "label": "FITQ2 5.7bpw", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 25.63, "w_emb": 26.64, "score": 96.4, "ci_lo": 95.5, "ci_hi": 97.1},
        {"key": "ud-q6_k_xl", "quant": "UD-Q6_K_XL", "label": "Unsloth UD-Q6_K_XL", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 29.89, "w_emb": 30.43, "score": 96.6, "ci_lo": 95.2, "ci_hi": 97.2},
        {"key": "ud-q8_k_xl", "quant": "UD-Q8_K_XL", "label": "Unsloth UD-Q8_K_XL", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 40.62, "w_emb": 41.64, "score": 97.2, "ci_lo": 96.0, "ci_hi": 97.5},
    ],
    "glimmer-1.5-30b": [
        {"key": "ora-exl3-1.9", "quant": "Ora-1.9bpw-OR-EXL3", "label": "EXL3 1.9bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 6.25, "w_emb": 6.94, "score": 38.5, "ci_lo": 36.8, "ci_hi": 40.2},
        {"key": "stq-2.00", "quant": "STQ-2.00bpw-Attn2.50", "label": "STQ-Basalt 2.00bpw", "format": "basalt-stq", "family": "stq", "kv": "BF16", "no_emb": 7.34, "w_emb": 8.10, "score": 54.4, "ci_lo": 52.6, "ci_hi": 56.2},
        {"key": "stq-2.50", "quant": "STQ-2.50bpw-Attn3.00", "label": "STQ-Basalt 2.50bpw", "format": "basalt-stq", "family": "stq", "kv": "BF16", "no_emb": 8.91, "w_emb": 9.67, "score": 76.1, "ci_lo": 74.5, "ci_hi": 77.7},
        {"key": "stq-2.91-rco", "quant": "STQ-2.91bpw-RCO", "label": "STQ-Basalt 2.91bpw", "format": "basalt-stq", "family": "stq", "kv": "BF16", "no_emb": 9.92, "w_emb": 10.68, "score": 84.3, "ci_lo": 82.9, "ci_hi": 85.7},
        {"key": "stq-3.00", "quant": "STQ-3.00bpw-Attn3.50", "label": "STQ-Basalt 3.00bpw", "format": "basalt-stq", "family": "stq", "kv": "BF16", "no_emb": 10.48, "w_emb": 11.24, "score": 88.5, "ci_lo": 87.2, "ci_hi": 89.8},
        {"key": "chimachima-iq2_m", "quant": "chimachima-IQ2_M", "label": "kaiPTQ IQ2_M", "format": "gguf-itq", "family": "gguf", "kv": "BF16", "no_emb": 11.49, "w_emb": 14.18, "score": 89.5, "ci_lo": 88.2, "ci_hi": 90.8},
        {"key": "exl3-kfc-3.35", "quant": "EXL3-KFC-3.35bpw", "label": "EXL3-KFC 3.35bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 11.59, "w_emb": 14.28, "score": 91.6, "ci_lo": 90.4, "ci_hi": 92.8},
        {"key": "stq-3.50", "quant": "STQ-3.50bpw-Attn4.00", "label": "STQ-Basalt 3.50bpw", "format": "basalt-stq", "family": "stq", "kv": "BF16", "no_emb": 12.05, "w_emb": 12.81, "score": 92.3, "ci_lo": 91.1, "ci_hi": 93.4},
        {"key": "fitq2-3.8", "quant": "FITQ2-3.8bpw", "label": "FITQ2 3.8bpw", "format": "fitq2", "family": "stq", "kv": "BF16", "no_emb": 13.32, "w_emb": 14.66, "score": 94.1, "ci_lo": 93.0, "ci_hi": 95.1},
        {"key": "exl3-sc-4.0", "quant": "EXL3-SC-4.0bpw", "label": "EXL3-SC 4.0bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 13.61, "w_emb": 16.30, "score": 96.1, "ci_lo": 95.2, "ci_hi": 97.0},
        {"key": "exl3-kfc-4.35", "quant": "EXL3-KFC-4.35bpw", "label": "EXL3-KFC 4.35bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 14.74, "w_emb": 17.43, "score": 98.5, "ci_lo": 97.9, "ci_hi": 99.1},
        {"key": "exl3-kfc-5.10", "quant": "EXL3-KFC-5.10bpw", "label": "EXL3-KFC 5.10bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 17.09, "w_emb": 19.78, "score": 99.3, "ci_lo": 98.8, "ci_hi": 99.7},
        {"key": "exl3-6.0", "quant": "EXL3-6.0bpw", "label": "EXL3 6.0bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 19.90, "w_emb": 22.59, "score": 99.6, "ci_lo": 99.2, "ci_hi": 99.8},
        {"key": "ud-q6_k_xl", "quant": "UD-Q6_K_XL", "label": "Unsloth UD-Q6_K_XL", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 24.80, "w_emb": 26.23, "score": 99.7, "ci_lo": 99.3, "ci_hi": 99.9},
        {"key": "q8_0", "quant": "Q8_0", "label": "GGUF Q8_0", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 28.17, "w_emb": 29.60, "score": 99.8, "ci_lo": 99.5, "ci_hi": 99.9},
    ],
    "inkling-2-mini": [
        {"key": "kaiptq-q1_0_xs", "quant": "chimachima-kaiPTQ-Q1_0_XS", "label": "kaiPTQ Q1_0_XS", "format": "kaiptq_gguf", "family": "gguf", "kv": "BF16", "no_emb": 4.79, "w_emb": 4.99, "score": 63.2, "ci_lo": 61.4, "ci_hi": 65.0},
        {"key": "kaiptq-q1_0_s", "quant": "chimachima-kaiPTQ-Q1_0_S", "label": "kaiPTQ Q1_0_S", "format": "kaiptq_gguf", "family": "gguf", "kv": "BF16", "no_emb": 4.99, "w_emb": 5.91, "score": 66.8, "ci_lo": 65.0, "ci_hi": 68.6},
        {"key": "kaiptq-q2_k_xxs", "quant": "chimachima-kaiPTQ-Q2_K_XXS", "label": "kaiPTQ Q2_K_XXS", "format": "kaiptq_gguf", "family": "gguf", "kv": "BF16", "no_emb": 6.24, "w_emb": 6.49, "score": 74.9, "ci_lo": 73.2, "ci_hi": 76.6},
        {"key": "kaiptq-q2_k_s", "quant": "chimachima-kaiPTQ-Q2_K_S", "label": "kaiPTQ Q2_K_S", "format": "kaiptq_gguf", "family": "gguf", "kv": "BF16", "no_emb": 7.74, "w_emb": 7.99, "score": 88.6, "ci_lo": 87.3, "ci_hi": 89.9},
        {"key": "kaiptq-q3_k_s", "quant": "chimachima-kaiPTQ-Q3_K_S", "label": "kaiPTQ Q3_K_S", "format": "kaiptq_gguf", "family": "gguf", "kv": "BF16", "no_emb": 9.74, "w_emb": 9.99, "score": 92.1, "ci_lo": 91.0, "ci_hi": 93.2},
        {"key": "exl3-3.10", "quant": "EXL3-3.10bpw", "label": "EXL3 3.10bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 10.46, "w_emb": 10.81, "score": 96.1, "ci_lo": 95.2, "ci_hi": 97.0},
        {"key": "kaiptq-q3_k_m", "quant": "chimachima-kaiPTQ-Q3_K_M", "label": "kaiPTQ Q3_K_M", "format": "kaiptq_gguf", "family": "gguf", "kv": "BF16", "no_emb": 11.67, "w_emb": 11.99, "score": 97.1, "ci_lo": 96.3, "ci_hi": 97.9},
        {"key": "exl3-4.10", "quant": "EXL3-4.10bpw", "label": "EXL3 4.10bpw", "format": "exl3", "family": "exl3", "kv": "BF16", "no_emb": 13.69, "w_emb": 14.04, "score": 97.9, "ci_lo": 97.2, "ci_hi": 98.5},
        {"key": "ud-iq4_xs", "quant": "UD-IQ4_XS", "label": "Unsloth UD-IQ4_XS", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 15.23, "w_emb": 15.72, "score": 98.2, "ci_lo": 97.6, "ci_hi": 98.7},
        {"key": "ud-q4_k_m", "quant": "UD-Q4_K_M", "label": "Unsloth UD-Q4_K_M", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 16.11, "w_emb": 16.60, "score": 98.3, "ci_lo": 97.7, "ci_hi": 98.8},
        {"key": "ud-q8_k_xl", "quant": "UD-Q8_K_XL", "label": "Unsloth UD-Q8_K_XL", "format": "gguf", "family": "gguf", "kv": "BF16", "no_emb": 21.93, "w_emb": 22.86, "score": 98.4, "ci_lo": 97.9, "ci_hi": 98.8},
    ],
    "mistral-5-nano": [
        {"key": "sushi-stq-1.75", "quant": "Sushi-STQ 1.75bpw", "label": "Sushi-STQ 1.75bpw", "format": "sushi-stq", "family": "stq", "kv": "FP8-MLA", "no_emb": 24.25, "w_emb": 25.06, "score": 56.1, "ci_lo": 54.3, "ci_hi": 57.9},
        {"key": "exl3-sc-2.12", "quant": "EXL3 sc_2.12bpw", "label": "EXL3 sc_2.12bpw", "format": "exl3", "family": "exl3", "kv": "FP8-MLA", "no_emb": 25.51, "w_emb": 26.12, "score": 75.6, "ci_lo": 74.0, "ci_hi": 77.2},
        {"key": "gyro-gguf", "quant": "Gyro-GGUF", "label": "Gyro-GGUF", "format": "gyro-gguf", "family": "gguf", "kv": "FP8-MLA", "no_emb": 26.75, "w_emb": 27.41, "score": 83.2, "ci_lo": 81.8, "ci_hi": 84.6},
        {"key": "gguf-chimachima", "quant": "GGUF chimachima", "label": "GGUF chimachima", "format": "gguf", "family": "gguf", "kv": "FP8-MLA", "no_emb": 29.48, "w_emb": 31.09, "score": 83.3, "ci_lo": 81.9, "ci_hi": 84.7},
        {"key": "exl3-sc-2.60", "quant": "EXL3 sc_2.60bpw", "label": "EXL3 sc_2.60bpw", "format": "exl3", "family": "exl3", "kv": "FP8-MLA", "no_emb": 31.25, "w_emb": 31.86, "score": 88.1, "ci_lo": 86.8, "ci_hi": 89.4},
        {"key": "sushi-stq-2.75", "quant": "Sushi-STQ 2.75bpw", "label": "Sushi-STQ 2.75bpw", "format": "sushi-stq", "family": "stq", "kv": "FP8-MLA", "no_emb": 34.92, "w_emb": 35.54, "score": 88.6, "ci_lo": 87.3, "ci_hi": 89.9},
        {"key": "exl3-sc-3.12", "quant": "EXL3 sc_3.12bpw", "label": "EXL3 sc_3.12bpw", "format": "exl3", "family": "exl3", "kv": "FP8-MLA", "no_emb": 37.30, "w_emb": 37.91, "score": 94.5, "ci_lo": 93.4, "ci_hi": 95.5},
        {"key": "exl3-sc-3.60", "quant": "EXL3 sc_3.60bpw", "label": "EXL3 sc_3.60bpw", "format": "exl3", "family": "exl3", "kv": "FP8-MLA", "no_emb": 43.04, "w_emb": 43.65, "score": 97.4, "ci_lo": 96.6, "ci_hi": 98.1},
        {"key": "gsq-rco-q3_k_xl", "quant": "GSQ-RCO Q3_K_XL", "label": "GGUF GSQ-RCO Q3_K_XL", "format": "gguf", "family": "gguf", "kv": "FP8-MLA", "no_emb": 49.12, "w_emb": 49.78, "score": 98.0, "ci_lo": 97.3, "ci_hi": 98.6},
        {"key": "ud-q3_k_xl", "quant": "UD-Q3_K_XL", "label": "Unsloth UD-Q3_K_XL", "format": "gguf", "family": "gguf", "kv": "FP8-MLA", "no_emb": 49.23, "w_emb": 49.89, "score": 98.1, "ci_lo": 97.4, "ci_hi": 98.7},
        {"key": "gguf-mxfp4", "quant": "GGUF MXFP4", "label": "GGUF MXFP4", "format": "gguf", "family": "gguf", "kv": "FP8-MLA", "no_emb": 52.51, "w_emb": 53.36, "score": 99.2, "ci_lo": 98.6, "ci_hi": 99.6},
    ],
}


def resolve_model_slug(slug_or_name: str) -> str:
    key = str(slug_or_name).strip().lower()
    if key in MODEL_SLUG_ALIASES:
        return MODEL_SLUG_ALIASES[key]
    raise KeyError(
        f"Unknown KIndex model {slug_or_name!r}; expected one of {TARGET_MODEL_SLUGS}"
    )


@dataclass(frozen=True)
class KIndexCheckpoint:
    """One checkpoint record on KIndex."""

    key: str
    quant: str
    label: str
    format: str
    family: str
    no_emb_gb: float
    w_emb_gb: float
    score: float
    ci_lo: Optional[float]
    ci_hi: Optional[float]
    kv: str
    act: str = "BF16"


class MonotonePCHIP:
    """Fritsch-Carlson piecewise cubic Hermite monotone interpolator (zero SciPy dependency)."""

    def __init__(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        *,
        y_ceil: float = 100.0,
    ) -> None:
        if len(xs) < 2 or len(xs) != len(ys):
            raise ValueError("MonotonePCHIP requires len(xs) == len(ys) >= 2")
        pts = sorted(zip((float(x) for x in xs), (float(y) for y in ys)), key=lambda t: t[0])
        # Deduplicate identical x values by taking max y
        dedup_x: List[float] = []
        dedup_y: List[float] = []
        for x, y in pts:
            if dedup_x and math.isclose(x, dedup_x[-1], abs_tol=1e-9):
                dedup_y[-1] = max(dedup_y[-1], y)
            else:
                dedup_x.append(x)
                dedup_y.append(y)
        # Enforce non-decreasing y
        for i in range(1, len(dedup_y)):
            if dedup_y[i] < dedup_y[i - 1]:
                dedup_y[i] = dedup_y[i - 1]

        self.x = dedup_x
        self.y = dedup_y
        self.y_ceil = max(float(y_ceil), self.y[-1])
        n = len(self.x)
        h = [self.x[i + 1] - self.x[i] for i in range(n - 1)]
        delta = [(self.y[i + 1] - self.y[i]) / h[i] for i in range(n - 1)]

        d = [0.0] * n
        for k in range(1, n - 1):
            if delta[k - 1] > 0.0 and delta[k] > 0.0:
                w1 = 2.0 * h[k] + h[k - 1]
                w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
            else:
                d[k] = 0.0

        # Endpoint derivatives (Fritsch-Carlson one-sided 3-point formula clamped to monotonicity)
        if n == 2:
            d[0] = delta[0]
            d[1] = delta[0]
        else:
            d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
            if d0 * delta[0] <= 0.0:
                d0 = 0.0
            elif abs(d0) > 3.0 * abs(delta[0]):
                d0 = 3.0 * delta[0]
            d[0] = max(0.0, d0)

            dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
            if dn * delta[-1] <= 0.0:
                dn = 0.0
            elif abs(dn) > 3.0 * abs(delta[-1]):
                dn = 3.0 * delta[-1]
            d[-1] = max(0.0, dn)

        self.h = h
        self.d = d

    def __call__(self, x_val: float) -> float:
        xv = float(x_val)
        if xv <= 0.0:
            return 0.0
        if xv <= self.x[0]:
            # Smooth monotone power decay toward 0.0
            ratio = xv / max(self.x[0], 1e-9)
            slope_norm = max(1.0, min(4.0, (self.d[0] * self.x[0]) / max(self.y[0], 1e-6)))
            return float(self.y[0] * (ratio ** slope_norm))
        if xv >= self.x[-1]:
            gap = max(1e-6, self.y_ceil - self.y[-1])
            rate = max(0.05, self.d[-1] / gap)
            return float(self.y_ceil - gap * math.exp(-rate * (xv - self.x[-1])))

        # Binary search interval
        lo, hi = 0, len(self.x) - 2
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.x[mid] <= xv <= self.x[mid + 1]:
                idx = mid
                break
            if xv < self.x[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            idx = max(0, min(len(self.x) - 2, lo))

        t = (xv - self.x[idx]) / self.h[idx]
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        val = (
            h00 * self.y[idx]
            + h10 * self.h[idx] * self.d[idx]
            + h01 * self.y[idx + 1]
            + h11 * self.h[idx] * self.d[idx + 1]
        )
        return max(0.0, min(self.y_ceil, float(val)))


@dataclass(frozen=True)
class KaiBrixEstimate:
    """Calibrated KaiBrix score prediction + uncertainty bounds for a quantized checkpoint."""

    model_slug: str
    effective_bpw: float
    no_emb_gb: float
    score: float
    est_lo: float
    est_hi: float
    size_curve_score: float
    distortion_curve_score: Optional[float]
    nearest_pareto_label: str
    nearest_pareto_gb: float
    nearest_pareto_score: float
    delta_vs_pareto_at_size: float
    kl_mnat: Optional[float] = None
    delta_ppl_pct: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KIndexModelCurve:
    """Fitted Pareto frontier + monotone PCHIP + asymptotic distortion estimator for one model."""

    slug: str
    display_name: str
    reference_repo: str
    gb_per_bpw: float
    bf16_no_emb_gb: float
    bf16_w_emb_gb: float
    score_ceiling: float
    pareto: Tuple[KIndexCheckpoint, ...]
    all_checkpoints: Tuple[KIndexCheckpoint, ...]
    pchip: MonotonePCHIP
    residual_sigma: float
    kl_scale: float
    ppl_scale: float

    def bpw_to_no_emb_gb(self, bpw: float) -> float:
        return float(bpw) * self.gb_per_bpw

    def no_emb_gb_to_bpw(self, no_emb_gb: float) -> float:
        return float(no_emb_gb) / max(self.gb_per_bpw, 1e-9)

    def distortion_score(
        self,
        *,
        kl_mnat: Optional[float] = None,
        delta_ppl_pct: Optional[float] = None,
    ) -> Optional[float]:
        if kl_mnat is None and delta_ppl_pct is None:
            return None
        kl_v = max(0.0, float(kl_mnat)) if kl_mnat is not None else 0.0
        ppl_v = max(0.0, float(delta_ppl_pct)) if delta_ppl_pct is not None else 0.0
        # Asymptotic rational distortion decay calibrated to KaiBrix ceiling
        loss_term = self.kl_scale * ((kl_v / 100.0) ** 1.15) + self.ppl_scale * ((ppl_v / 5.0) ** 1.10)
        return float(self.score_ceiling / (1.0 + loss_term))

    def estimate(
        self,
        *,
        effective_bpw: Optional[float] = None,
        no_emb_gb: Optional[float] = None,
        kl_mnat: Optional[float] = None,
        delta_ppl_pct: Optional[float] = None,
    ) -> KaiBrixEstimate:
        if effective_bpw is None and no_emb_gb is None:
            raise ValueError("Must provide at least one of effective_bpw or no_emb_gb")
        if no_emb_gb is None:
            assert effective_bpw is not None
            gb = self.bpw_to_no_emb_gb(float(effective_bpw))
            bpw = float(effective_bpw)
        else:
            gb = float(no_emb_gb)
            bpw = self.no_emb_gb_to_bpw(gb) if effective_bpw is None else float(effective_bpw)

        if gb < 0.0 or not math.isfinite(gb):
            raise ValueError(f"no_emb_gb must be finite >= 0, got {gb}")
        if kl_mnat is not None and not math.isfinite(float(kl_mnat)):
            raise ValueError(f"kl_mnat must be finite, got {kl_mnat}")
        if delta_ppl_pct is not None and not math.isfinite(float(delta_ppl_pct)):
            raise ValueError(f"delta_ppl_pct must be finite, got {delta_ppl_pct}")

        s_size = self.pchip(gb)
        s_dist = self.distortion_score(kl_mnat=kl_mnat, delta_ppl_pct=delta_ppl_pct)

        if s_dist is None:
            score = s_size
            mismatch_unc = 0.0
        else:
            # Combine size-frontier prior and measured distortion curve monotonically
            score = 0.55 * s_size + 0.45 * s_dist
            score = max(0.0, min(self.score_ceiling, score))
            mismatch_unc = 0.35 * abs(s_size - s_dist)

        nearest = min(self.pareto, key=lambda c: abs(c.no_emb_gb - gb))
        # Local CI half-width from nearest Pareto point when present
        ci_half = self.residual_sigma
        if nearest.ci_lo is not None and nearest.ci_hi is not None:
            ci_half = max(ci_half, 0.5 * (nearest.ci_hi - nearest.ci_lo))
        half_width = max(0.4, ci_half + mismatch_unc)
        est_lo = max(0.0, round(score - half_width, 2))
        est_hi = min(100.0, round(score + half_width, 2))

        return KaiBrixEstimate(
            model_slug=self.slug,
            effective_bpw=round(bpw, 4),
            no_emb_gb=round(gb, 3),
            score=round(score, 2),
            est_lo=est_lo,
            est_hi=est_hi,
            size_curve_score=round(s_size, 2),
            distortion_curve_score=round(s_dist, 2) if s_dist is not None else None,
            nearest_pareto_label=nearest.label,
            nearest_pareto_gb=round(nearest.no_emb_gb, 2),
            nearest_pareto_score=round(nearest.score, 2),
            delta_vs_pareto_at_size=round(score - s_size, 2),
            kl_mnat=round(float(kl_mnat), 3) if kl_mnat is not None else None,
            delta_ppl_pct=round(float(delta_ppl_pct), 4) if delta_ppl_pct is not None else None,
        )


def load_kindex_snapshot(
    snapshot_path: Optional[str | Path] = None,
) -> Tuple[Dict[str, List[KIndexCheckpoint]], str]:
    """Load KIndex checkpoints for the 4 target models (JSON file or embedded Pareto fallback)."""
    candidates: List[Path] = []
    if snapshot_path is not None:
        candidates.append(Path(snapshot_path))
    env_p = os.environ.get("FRANK_KINDEX_SNAPSHOT")
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(DEFAULT_KINDEX_SNAPSHOT_PATH)

    chosen_path: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            chosen_path = cand
            break

    out: Dict[str, List[KIndexCheckpoint]] = {}
    if chosen_path is not None:
        raw = json.loads(chosen_path.read_text(encoding="utf-8"))
        for slug in TARGET_MODEL_SLUGS:
            block = raw.get(slug, {})
            ckpts_raw = block.get("initial", {}).get("checkpoints", [])
            parsed: List[KIndexCheckpoint] = []
            for c in ckpts_raw:
                no_emb = c.get("no_emb")
                score = c.get("score")
                if no_emb is None or score is None:
                    continue
                parsed.append(
                    KIndexCheckpoint(
                        key=str(c.get("key", "")),
                        quant=str(c.get("quant", "")),
                        label=str(c.get("label", c.get("quant", ""))),
                        format=str(c.get("format", "other")),
                        family=str(c.get("family", "other")),
                        no_emb_gb=float(no_emb),
                        w_emb_gb=float(c.get("w_emb") if c.get("w_emb") is not None else no_emb),
                        score=float(score),
                        ci_lo=float(c["ci_lo"]) if c.get("ci_lo") is not None else None,
                        ci_hi=float(c["ci_hi"]) if c.get("ci_hi") is not None else None,
                        kv=str(c.get("kv", "BF16")),
                        act=str(c.get("act", "BF16")),
                    )
                )
            out[slug] = parsed
        return out, str(chosen_path)

    for slug in TARGET_MODEL_SLUGS:
        out[slug] = [
            KIndexCheckpoint(
                key=str(c["key"]),
                quant=str(c["quant"]),
                label=str(c["label"]),
                format=str(c["format"]),
                family=str(c["family"]),
                no_emb_gb=float(c["no_emb"]),
                w_emb_gb=float(c["w_emb"]),
                score=float(c["score"]),
                ci_lo=float(c["ci_lo"]) if c.get("ci_lo") is not None else None,
                ci_hi=float(c["ci_hi"]) if c.get("ci_hi") is not None else None,
                kv=str(c.get("kv", "BF16")),
            )
            for c in _EMBEDDED_PARETO_SNAPSHOT[slug]
        ]
    return out, "embedded_pareto_snapshot"


def extract_pareto_frontier(
    checkpoints: Sequence[KIndexCheckpoint],
    *,
    default_kv: Optional[str] = None,
    include_bf16_ref: bool = False,
    min_score: float = 5.0,
) -> List[KIndexCheckpoint]:
    """Extract strictly increasing KaiBrix Pareto frontier over ascending `no_emb_gb`."""
    filtered = [
        c for c in checkpoints
        if (default_kv is None or c.kv == default_kv)
        and (include_bf16_ref or c.format != "bf16")
        and c.score >= float(min_score)
    ]
    if not filtered:
        filtered = list(checkpoints)
    pts = sorted(filtered, key=lambda c: (c.no_emb_gb, -c.score))
    pareto: List[KIndexCheckpoint] = []
    best_score = -1e9
    for c in pts:
        if c.score > best_score:
            best_score = c.score
            pareto.append(c)
    return pareto


def fit_kindex_model(
    slug_or_name: str,
    *,
    snapshot_path: Optional[str | Path] = None,
) -> KIndexModelCurve:
    """Fit monotone PCHIP + asymptotic distortion curve for one KIndex target model."""
    slug = resolve_model_slug(slug_or_name)
    spec = MODEL_REFERENCE_SPECS[slug]
    all_by_slug, _ = load_kindex_snapshot(snapshot_path=snapshot_path)
    all_ckpts = all_by_slug[slug]
    pareto = extract_pareto_frontier(all_ckpts, default_kv=str(spec["default_kv"]), include_bf16_ref=False)
    if len(pareto) < 2:
        pareto = extract_pareto_frontier(all_ckpts, default_kv=None, include_bf16_ref=True)

    xs = [c.no_emb_gb for c in pareto]
    ys = [c.score for c in pareto]
    pchip = MonotonePCHIP(xs, ys, y_ceil=float(spec["score_ceiling"]))

    # Leave-one-out interior PCHIP residual RMSE for empirical curve uncertainty
    loo_errs: List[float] = []
    if len(pareto) >= 4:
        for i in range(1, len(pareto) - 1):
            sub_x = xs[:i] + xs[i + 1 :]
            sub_y = ys[:i] + ys[i + 1 :]
            sub_p = MonotonePCHIP(sub_x, sub_y, y_ceil=float(spec["score_ceiling"]))
            loo_errs.append(abs(sub_p(xs[i]) - ys[i]))
    residual_sigma = max(0.5, math.sqrt(sum(e * e for e in loo_errs) / max(1, len(loo_errs)))) if loo_errs else 1.2

    # Calibrate distortion sensitivity scales per model regime (dense vs MoE)
    is_dense = slug == "glimmer-1.5-30b"
    kl_scale = 0.085 if is_dense else 0.095
    ppl_scale = 0.065 if is_dense else 0.075

    return KIndexModelCurve(
        slug=slug,
        display_name=str(spec["display_name"]),
        reference_repo=str(spec["reference_repo"]),
        gb_per_bpw=float(spec["gb_per_bpw"]),
        bf16_no_emb_gb=float(spec["bf16_no_emb_gb"]),
        bf16_w_emb_gb=float(spec["bf16_w_emb_gb"]),
        score_ceiling=float(spec["score_ceiling"]),
        pareto=tuple(pareto),
        all_checkpoints=tuple(all_ckpts),
        pchip=pchip,
        residual_sigma=round(residual_sigma, 3),
        kl_scale=kl_scale,
        ppl_scale=ppl_scale,
    )


def fit_all_kindex_models(
    *,
    snapshot_path: Optional[str | Path] = None,
) -> Dict[str, KIndexModelCurve]:
    """Fit KIndex curves for all 4 target models."""
    return {slug: fit_kindex_model(slug, snapshot_path=snapshot_path) for slug in TARGET_MODEL_SLUGS}


FRANK_LADDER_TIER_ORDER: Tuple[str, ...] = ("nl", "compact", "q2")
FRANK_SHIPPED_TIER_ORDER: Tuple[str, ...] = ("nl", "compact", "q2", "q2-xs")

_RECEIPT_FILENAMES: Dict[str, str] = {
    "qwen4-35b-a3b": "qwen4_35b_a3b_frank_receipt.json",
    "glimmer-1.5-30b": "muse_glimmer_30b_frank_receipt.json",
    "inkling-2-mini": "inkling2_mini_frank_receipt.json",
    "mistral-5-nano": "mistral_5_nano_frank_receipt.json",
}

DEFAULT_FRANK_LADDER_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "qwen4-35b-a3b": {
        "nl": {
            "tier_label": "Frank nl/ (NVFP4 + FP8 spine)",
            "no_emb_gb": 21.316,
            "effective_bpw": 4.7568,
            "kl_mnat": 35.58,
            "delta_ppl_pct": -0.23,
            "source": "results/qwen4_35b_a3b_frank_receipt.json",
        },
        "compact": {
            "tier_label": "Frank compact/ (Mode-C + top-K NVFP4 + Law-5 spine)",
            "no_emb_gb": 15.807,
            "effective_bpw": 3.9812,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/qwen4_35b_a3b_frank_receipt.json",
        },
        "q2": {
            "tier_label": "Frank q2-xs/ (Mode-C sub-2.5 bpw + Law-5 spine)",
            "no_emb_gb": 10.771,
            "effective_bpw": 3.1069,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/qwen4_35b_a3b_frank_receipt.json",
        },
        "q2-xs": {
            "tier_label": "Frank q2-xs/ (Mode-C sub-2.5 bpw + Law-5 spine)",
            "no_emb_gb": 10.771,
            "effective_bpw": 3.1069,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/qwen4_35b_a3b_frank_receipt.json",
        },
    },
    "glimmer-1.5-30b": {
        "nl": {
            "tier_label": "Frank nl/ (NVFP4 + SVD-64/32 + FP8 attn)",
            "no_emb_gb": 17.171,
            "effective_bpw": 6.3319,
            "kl_mnat": 8.21,
            "delta_ppl_pct": 0.32,
            "source": "results/muse_glimmer_30b_frank_receipt.json",
        },
        "compact": {
            "tier_label": "Frank compact/ (Mode-C + SVD-64/32 + FP8 attn)",
            "no_emb_gb": 13.333,
            "effective_bpw": 5.3007,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/muse_glimmer_30b_frank_receipt.json",
        },
        "q2": {
            "tier_label": "Frank q2/ (Mode-C q2 + SVD-64/32 + FP8 attn)",
            "no_emb_gb": 10.399,
            "effective_bpw": 3.2793,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/muse_glimmer_30b_frank_receipt.json",
        },
        "q2-xs": {
            "tier_label": "Frank q2-xs/ (Mode-C q2-xs + SVD-32 + FP8 attn)",
            "no_emb_gb": 6.91,
            "effective_bpw": 2.2179,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/muse_glimmer_30b_frank_receipt.json",
        },
    },
    "inkling-2-mini": {
        "nl": {
            "tier_label": "Frank nl/ (NVFP4 + 3x-loop Law-5 + FP8 attn)",
            "no_emb_gb": 15.295,
            "effective_bpw": 5.1109,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/inkling2_mini_frank_receipt.json",
        },
        "compact": {
            "tier_label": "Frank compact/ (Mode-C + 3x-loop Law-5 + FP8 attn)",
            "no_emb_gb": 10.928,
            "effective_bpw": 3.7869,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/inkling2_mini_frank_receipt.json",
        },
        "q2": {
            "tier_label": "Frank q2/ (Mode-C q2 + 3x-loop Law-5)",
            "no_emb_gb": 8.093,
            "effective_bpw": 2.5876,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/inkling2_mini_frank_receipt.json",
        },
        "q2-xs": {
            "tier_label": "Frank q2-xs/ (Mode-C q2-xs + 3x-loop Law-5)",
            "no_emb_gb": 6.99,
            "effective_bpw": 2.2532,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/inkling2_mini_frank_receipt.json",
        },
    },
    "mistral-5-nano": {
        "nl": {
            "tier_label": "Frank nl/ (NVFP4 + Law-5 GDP/DSA/FP32 spine)",
            "no_emb_gb": 58.124,
            "effective_bpw": 5.0325,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/mistral_5_nano_frank_receipt.json",
        },
        "compact": {
            "tier_label": "Frank compact/ (Mode-C + top-K NVFP4 + Law-5 spine)",
            "no_emb_gb": 36.507,
            "effective_bpw": 3.0257,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/mistral_5_nano_frank_receipt.json",
        },
        "q2": {
            "tier_label": "Frank q2-xs/ (Mode-C sub-2.5 bpw + Law-5 spine)",
            "no_emb_gb": 27.112,
            "effective_bpw": 2.2753,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/mistral_5_nano_frank_receipt.json",
        },
        "q2-xs": {
            "tier_label": "Frank q2-xs/ (Mode-C sub-2.5 bpw + Law-5 spine)",
            "no_emb_gb": 27.112,
            "effective_bpw": 2.2753,
            "kl_mnat": None,
            "delta_ppl_pct": None,
            "source": "results/mistral_5_nano_frank_receipt.json",
        },
    },
}


def load_frank_receipt_profiles(
    results_dir: Optional[str | Path] = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load exact shipped tier metrics from `results/*_frank_receipt.json` when present."""
    res_dir = (
        Path(results_dir)
        if results_dir is not None
        else (Path(__file__).resolve().parents[1] / "results")
    )
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for slug in TARGET_MODEL_SLUGS:
        fname = _RECEIPT_FILENAMES.get(slug)
        if not fname:
            continue
        rpath = res_dir / fname
        if not rpath.is_file():
            continue
        data = json.loads(rpath.read_text(encoding="utf-8"))
        tiers_out: Dict[str, Dict[str, Any]] = {}
        for t in data.get("tiers", []):
            tname = str(t.get("tier", ""))
            if not tname:
                continue
            ba = t.get("byte_accounting", {})
            ke = t.get("kindex_estimate", {})
            bpw = ba.get("effective_bpw", ke.get("effective_bpw"))
            no_emb = ke.get("no_emb_gb")
            if bpw is None or no_emb is None:
                continue
            tiers_out[tname] = {
                "tier_label": f"Frank {tname}/ ({t.get('preset', tname)})",
                "no_emb_gb": float(no_emb),
                "effective_bpw": float(bpw),
                "kl_mnat": ke.get("kl_mnat"),
                "delta_ppl_pct": ke.get("delta_ppl_pct"),
                "source": f"results/{fname}",
            }
        if tiers_out:
            out[slug] = tiers_out
    return out


def estimate_kaibrix_score(
    slug_or_name: str,
    *,
    effective_bpw: Optional[float] = None,
    no_emb_gb: Optional[float] = None,
    kl_mnat: Optional[float] = None,
    delta_ppl_pct: Optional[float] = None,
    snapshot_path: Optional[str | Path] = None,
) -> KaiBrixEstimate:
    """Convenience one-shot estimator for `(effective_bpw / no_emb_gb, kl_mnat, delta_ppl_pct)`."""
    curve = fit_kindex_model(slug_or_name, snapshot_path=snapshot_path)
    return curve.estimate(
        effective_bpw=effective_bpw,
        no_emb_gb=no_emb_gb,
        kl_mnat=kl_mnat,
        delta_ppl_pct=delta_ppl_pct,
    )


def estimate_frank_ladder(
    slug_or_name: str,
    *,
    tiers: Sequence[str] = FRANK_LADDER_TIER_ORDER,
    snapshot_path: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
) -> Dict[str, KaiBrixEstimate]:
    """Estimate calibrated KaiBrix scores across Frank tiers (preferring verified receipts)."""
    slug = resolve_model_slug(slug_or_name)
    curve = fit_kindex_model(slug, snapshot_path=snapshot_path)
    receipt_specs = load_frank_receipt_profiles(results_dir=results_dir).get(slug, {})
    fallback_specs = DEFAULT_FRANK_LADDER_PROFILES[slug]
    out: Dict[str, KaiBrixEstimate] = {}
    for tier in tiers:
        if tier in receipt_specs:
            sp = receipt_specs[tier]
        elif tier == "q2" and "q2-xs" in receipt_specs:
            sp = receipt_specs["q2-xs"]
        else:
            sp = fallback_specs[tier]
        out[tier] = curve.estimate(
            effective_bpw=sp["effective_bpw"],
            no_emb_gb=sp["no_emb_gb"],
            kl_mnat=sp["kl_mnat"],
            delta_ppl_pct=sp["delta_ppl_pct"],
        )
    return out
