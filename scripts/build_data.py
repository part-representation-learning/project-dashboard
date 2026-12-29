#!/usr/bin/env python3
"""Build verified static JSON payloads for the research dashboard from eval receipts."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

DASH_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = DASH_ROOT.parent
RECEIPTS_DIR = REPO_ROOT / ".tmp" / "dashboard_receipts"
DATA_OUT = DASH_ROOT / "static" / "data"

# Canonical variant metadata (exact PyTorch parameter counts from exp_config.yaml logs)
VARIANT_SPECS: List[Dict[str, Any]] = [
    {
        "run_name": "e0_baseline_bico_detr",
        "code": "E0",
        "label": "BiCo + Legacy Slot-DETR",
        "short_label": "Baseline",
        "group": "Baseline",
        "status": "completed",
        "fusion": "bico",
        "norm": "points",
        "proj_mode": "separate",
        "pt_update": False,
        "pt_mlp": False,
        "slot_sa": True,
        "slot_ffn": True,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 38457609,
        "params_by_component": {"fuser": 6856840, "slot": 29564929, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "unchanged",
            "proj": "unchanged",
            "pt_update": "removed",
            "pt_mlp": "removed",
            "slot_sa": "unchanged",
            "slot_ffn": "unchanged",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["No CATS point broadcast update", "No per-layer point MLP"],
        "added_items": ["Reference CVPR Findings 2026 baseline (3-layer decoder, 10K PartNet)"],
        "logic_summary": "Cross-attention normalizes across the 10,000 points per slot (rows of A sum to 1), producing a spatial footprint rather than a per-point competition assignment. Partlet tokens are updated via residual Slot Self-Attn + Cross-Attn + Slot FFN, while point features remain static across all decoder layers.",
        "equation_note": "A_{ip} = \\operatorname{softmax}_{p}\\left(\\frac{(W_q s_i)\\cdot(W_k x_p)}{\\sqrt{d}}\\right), \\qquad \\sum_{p=1}^{N} A_{ip} = 1",
    },
    {
        "run_name": "e1_bico_cats_slotnorm",
        "code": "E1",
        "label": "BiCo + Slot-Axis Softmax",
        "short_label": "Slot-Axis Norm",
        "group": "Normalization",
        "status": "completed",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "separate",
        "pt_update": False,
        "pt_mlp": False,
        "slot_sa": True,
        "slot_ffn": True,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 38457633,
        "params_by_component": {"fuser": 6856840, "slot": 29564953, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "unchanged",
            "pt_update": "removed",
            "pt_mlp": "removed",
            "slot_sa": "unchanged",
            "slot_ffn": "unchanged",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed point-axis softmax denominator"],
        "added_items": ["Slot-axis softmax with learnable vMF log-scale (kappa init 10.0)", "Area-normalized M-step sum_p S*v / sum_p S"],
        "logic_summary": "Isolates the advisor's denominator hypothesis with identical capacity (+24 scalars for 3 layers x 8 heads). Each 3D point now splits unit probability mass across the 32 partlets, directly implementing CATS Step (1) soft k-means competition.",
        "equation_note": "S_{pi} = \\frac{e^{\\kappa\\,(W_k x_p)\\cdot(W_q s_i)}}{\\sum_{j=1}^{K} e^{\\kappa\\,(W_k x_p)\\cdot(W_q s_j)}}, \\qquad \\sum_{i=1}^{K} S_{pi} = 1",
    },
    {
        "run_name": "e2a_bico_cats_ptupd",
        "code": "E2a",
        "label": "BiCo + Slot-Axis + Point Broadcast",
        "short_label": "Point Broadcast",
        "group": "Point Update",
        "status": "completed",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "separate",
        "pt_update": True,
        "pt_mlp": False,
        "slot_sa": True,
        "slot_ffn": True,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 38466876,
        "params_by_component": {"fuser": 6856840, "slot": 29574196, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "unchanged",
            "pt_update": "added",
            "pt_mlp": "removed",
            "slot_sa": "unchanged",
            "slot_ffn": "unchanged",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed static point features across decoder layers"],
        "added_items": ["CATS Steps (3)-(4): re-score assignment and broadcast updated partlet back to each point"],
        "logic_summary": "After updating partlets, recomputes point-to-partlet similarity and nudges each point feature toward its assigned partlet center (gated residual). Points belonging to the same part grow more coherent across layers.",
        "equation_note": "x_p^{\\ell+1} = \\operatorname{Norm}\\!\\left(x_p^{\\ell} + \\alpha \\sum_{i=1}^{K} S^{(1)}_{pi}\\, s_i^{\\ell+1}\\right)",
    },
    {
        "run_name": "e2b_bico_cats_ptupd_mlp",
        "code": "E2b",
        "label": "BiCo + Full CATS + Point MLP",
        "short_label": "Full CATS + MLP",
        "group": "Point Update",
        "status": "completed",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "separate",
        "pt_update": True,
        "pt_mlp": True,
        "slot_sa": True,
        "slot_ffn": True,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 45556284,
        "params_by_component": {"fuser": 6856840, "slot": 36663604, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "unchanged",
            "pt_update": "added",
            "pt_mlp": "added",
            "slot_sa": "unchanged",
            "slot_ffn": "unchanged",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed static point features across decoder layers"],
        "added_items": ["CATS Steps (3)-(4) point broadcast", "Per-layer residual 2x Point MLP (768 -> 1536 -> 768)"],
        "logic_summary": "Completes the CATS block by adding the residual GELU MLP on updated point features (analogous to CATS's E1, E2 MLP), giving the highest strict label-aware mIoU (0.600) across all 10 completed runs.",
        "equation_note": "x_p^{\\ell+1} \\leftarrow x_p^{\\ell+1} + E_2\\,\\operatorname{GELU}(E_1 x_p^{\\ell+1} + e_1) + e_2",
    },
    {
        "run_name": "e3_bico_cats_softmax_head",
        "code": "E3",
        "label": "BiCo + CATS + Softmax Mask Head",
        "short_label": "Softmax Head",
        "group": "Mask Head",
        "status": "completed",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "separate",
        "pt_update": True,
        "pt_mlp": False,
        "slot_sa": True,
        "slot_ffn": True,
        "slot_init": "learned",
        "mask_head": "softmax",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 38466876,
        "params_by_component": {"fuser": 6856840, "slot": 29574196, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "unchanged",
            "pt_update": "added",
            "pt_mlp": "removed",
            "slot_sa": "unchanged",
            "slot_ffn": "unchanged",
            "slot_init": "unchanged",
            "mask_head": "modified",
        },
        "removed_items": ["Removed independent per-slot sigmoid mask head and overlap penalty"],
        "added_items": ["Exclusive slot-axis softmax mask head trained with per-point cross-entropy + 0.5x dustbin"],
        "logic_summary": "Tests whether slot-axis competition should also replace the final sigmoid mask head. On 3D PartNet it hurts sharply (-0.068 label-aware vs. Point Broadcast): unused dustbin slots absorb background mass and compete along part boundaries.",
        "equation_note": "M_{pi} = \\frac{e^{\\kappa\\, s_i \\cdot x_p}}{\\sum_{j=1}^{K} e^{\\kappa\\, s_j \\cdot x_p}} \\quad (\\text{cross-entropy loss})",
    },
    {
        "run_name": "e4_bico_cats_fps_init",
        "code": "E4",
        "label": "BiCo + CATS + 3D FPS Register Init",
        "short_label": "FPS Init",
        "group": "Initialization",
        "status": "completed",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "separate",
        "pt_update": True,
        "pt_mlp": False,
        "slot_sa": True,
        "slot_ffn": True,
        "slot_init": "fps_voronoi",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 38442300,
        "params_by_component": {"fuser": 6856840, "slot": 29549620, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "unchanged",
            "pt_update": "added",
            "pt_mlp": "removed",
            "slot_sa": "unchanged",
            "slot_ffn": "unchanged",
            "slot_init": "modified",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed learned cross-shape partlet prototypes"],
        "added_items": ["Deterministic 3D farthest-point Voronoi cell-mean initialization"],
        "logic_summary": "Adapts the RATS/CATS 2D grid-cell mean init to 3D via FPS Voronoi cells. Fails badly (0.420 unlabeled, 0.065 label-aware): spatial centers vary unpredictably across object poses and scales, breaking cross-shape semantic correspondence.",
        "equation_note": "s_i^0 = \\operatorname{Normalize}\\!\\left(\\frac{1}{|B_i|}\\sum_{p \\in B_i} x_p^0\\right), \\quad B_i = \\text{3D FPS Voronoi cell}",
    },
    {
        "run_name": "e5_bico_cats_sharedW",
        "code": "E5",
        "label": "BiCo + Shared-W (No Slot SA/FFN)",
        "short_label": "BiCo Shared-W",
        "group": "Simplification",
        "status": "completed",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "shared_w",
        "pt_update": True,
        "pt_mlp": False,
        "slot_sa": False,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 11880978,
        "params_by_component": {"fuser": 6856840, "slot": 2988298, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "modified",
            "pt_update": "added",
            "pt_mlp": "removed",
            "slot_sa": "removed",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed separate W_q, W_k, W_v matrices", "Removed slot-to-slot self-attention", "Removed Slot FFN"],
        "added_items": ["Single shared projection W per layer (metric distance Wx . Ws)", "CATS point broadcast update"],
        "logic_summary": "Implements Alan's shared-W comment (W_q = W_k = W_v = W) so similarity stays a valid distance measure, cutting 69.1% of parameters (38.46M to 11.88M) while still beating the baseline on unlabeled and relaxed mIoU.",
        "equation_note": "S_{pi} = \\operatorname{softmax}_i\\!\\big(\\kappa\\,(W x_p)\\cdot(W s_i)\\big), \\qquad W_q = W_k = W_v = W",
    },
    {
        "run_name": "e6_linear_cats_sharedW",
        "code": "E6",
        "label": "Linear Fusion + Shared-W (No Point MLP)",
        "short_label": "Linear Shared-W",
        "group": "Simplification",
        "status": "completed",
        "fusion": "linear",
        "norm": "slots",
        "proj_mode": "shared_w",
        "pt_update": True,
        "pt_mlp": False,
        "slot_sa": False,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 5961226,
        "params_by_component": {"fuser": 937088, "slot": 2988298, "projectors": 2035840},
        "changes": {
            "fusion": "modified",
            "norm": "modified",
            "proj": "modified",
            "pt_update": "added",
            "pt_mlp": "removed",
            "slot_sa": "removed",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed 16-NN BiCo cross-attention fuser", "Removed separate W_q, W_k, W_v matrices", "Removed slot self-attention and slot FFN"],
        "added_items": ["Modality-normalized Linear fusion (no kNN required)", "Single shared projection W per layer"],
        "logic_summary": "Removes both BiCo spatial neighborhood attention and per-layer point MLPs (-84.5% params, 5.96M). Loses -0.047 label-aware vs. Baseline, showing nonlinear capacity is needed once BiCo is removed.",
        "equation_note": "x_p^0 = W_f\\,[\\operatorname{LN}(g_p) \\,||\\, \\operatorname{LN}(u_p)]",
    },
    {
        "run_name": "e7_linear_cats_sharedW_mlp",
        "code": "E7",
        "label": "Linear Fusion + Shared-W + Point MLP",
        "short_label": "Linear + MLP (Rec.)",
        "group": "Simplification",
        "status": "completed",
        "recommended": True,
        "fusion": "linear",
        "norm": "slots",
        "proj_mode": "shared_w",
        "pt_update": True,
        "pt_mlp": True,
        "slot_sa": False,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 13050634,
        "params_by_component": {"fuser": 937088, "slot": 10077706, "projectors": 2035840},
        "changes": {
            "fusion": "modified",
            "norm": "modified",
            "proj": "modified",
            "pt_update": "added",
            "pt_mlp": "added",
            "slot_sa": "removed",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed 16-NN BiCo cross-attention fuser (6.86M -> 0.94M)", "Removed separate W_q, W_k, W_v matrices", "Removed slot-to-slot self-attention", "Removed Slot FFN"],
        "added_items": ["Modality-normalized Linear fusion (kNN-free)", "Shared-W slot-axis vMF competition + area-normalized M-step", "CATS point broadcast update", "Residual 2x Point MLP per layer"],
        "logic_summary": "Best overall efficiency-accuracy point: 66.1% fewer parameters (13.05M vs. 38.46M), zero kNN dependency at fusion time, highest unlabeled mIoU (0.784, +0.023 vs. Baseline) and highest relaxed mIoU (0.762, +0.013), matching label-aware mIoU (-0.001).",
        "equation_note": "S_{pi} = \\operatorname{softmax}_i(\\kappa\\, Wx_p \\cdot Ws_i), \\quad x_p^{\\ell+1} = \\operatorname{MLP}(\\operatorname{Norm}(x_p^{\\ell} + \\alpha S^{(1)} s^{\\ell+1}))",
    },
    {
        "run_name": "e8_linear_cats_weightfree",
        "code": "E8",
        "label": "Linear Fusion + Weight-Free CATS",
        "short_label": "Weight-Free",
        "group": "Simplification",
        "status": "completed",
        "fusion": "linear",
        "norm": "slots",
        "proj_mode": "none",
        "pt_update": True,
        "pt_mlp": False,
        "slot_sa": False,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "softmax",
        "direct_mask_head": True,
        "layers": 3,
        "params_total": 3010571,
        "params_by_component": {"fuser": 937088, "slot": 37643, "projectors": 2035840},
        "changes": {
            "fusion": "modified",
            "norm": "modified",
            "proj": "removed",
            "pt_update": "added",
            "pt_mlp": "removed",
            "slot_sa": "removed",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "modified",
        },
        "removed_items": ["Removed BiCo fuser", "Removed all attention projection matrices", "Removed slot SA, slot FFN, and point MLP", "Removed sigmoid mask head"],
        "added_items": ["Pure parameter-free cosine vMF assignment + broadcast (37.6K decoder params total)"],
        "logic_summary": "Extreme simplification matching pure weight-free CATS (-92.2% total params, 3.01M; decoder holds only 32 learned slot tokens + scalars). Stable training with softmax mask head, but clearly under-capacity (0.698 / 0.482).",
        "equation_note": "S_{pi} = \\operatorname{softmax}_i\\!\\big(\\kappa\\,\\hat{x}_p \\cdot \\hat{s}_i\\big), \\qquad \\hat{r}_i = \\operatorname{Normalize}\\!\\left(\\frac{\\sum_p S_{pi} x_p}{\\sum_p S_{pi}}\\right)",
    },
    {
        "run_name": "e9a_linear_cats_sharedW_mlp_selfattn",
        "code": "E9a",
        "label": "Linear + Shared-W + Point MLP + Slot SA",
        "short_label": "Linear + MLP + SA",
        "group": "Follow-Up (Running)",
        "status": "running",
        "fusion": "linear",
        "norm": "slots",
        "proj_mode": "shared_w",
        "pt_update": True,
        "pt_mlp": True,
        "slot_sa": True,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 20142346,
        "params_by_component": {"fuser": 937088, "slot": 17169418, "projectors": 2035840},
        "changes": {
            "fusion": "modified",
            "norm": "modified",
            "proj": "modified",
            "pt_update": "added",
            "pt_mlp": "added",
            "slot_sa": "unchanged",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed BiCo fuser", "Removed separate W_q, W_k, W_v matrices", "Removed slot FFN"],
        "added_items": ["Restores slot-to-slot self-attention on top of the recommended Linear + Shared-W + Point MLP block"],
        "logic_summary": "Tests whether adding slot-to-slot communication back on top of Linear + Shared-W + Point MLP recovers the remaining label-aware gap against Full CATS + MLP (0.586 vs. 0.600). Currently training on Slurm.",
        "equation_note": "s \\leftarrow s + \\operatorname{SelfAttn}(s) \\quad \\text{added after area-normalized M-step}",
    },
    {
        "run_name": "e9b_bico_cats_sharedW_mlp",
        "code": "E9b",
        "label": "BiCo + Shared-W + Point MLP",
        "short_label": "BiCo + MLP",
        "group": "Follow-Up (Running)",
        "status": "running",
        "fusion": "bico",
        "norm": "slots",
        "proj_mode": "shared_w",
        "pt_update": True,
        "pt_mlp": True,
        "slot_sa": False,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 18970386,
        "params_by_component": {"fuser": 6856840, "slot": 10077706, "projectors": 2035840},
        "changes": {
            "fusion": "unchanged",
            "norm": "modified",
            "proj": "modified",
            "pt_update": "added",
            "pt_mlp": "added",
            "slot_sa": "removed",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed separate W_q, W_k, W_v matrices", "Removed slot self-attention and slot FFN"],
        "added_items": ["Combines spatial BiCo fusion with Shared-W CATS + Point MLP"],
        "logic_summary": "Isolates whether BiCo spatial fusion adds complementary local geometry on top of the Shared-W + Point MLP decoder (18.97M = -50.7% vs. Baseline). Currently training on Slurm.",
        "equation_note": "x_p^0 = \\operatorname{BiCo}(g_p, u_p, \\text{16-NN}) \\;\\to\\; \\text{Shared-W CATS + Point MLP}",
    },
    {
        "run_name": "e9c_linear_cats_weightfree_mlp",
        "code": "E9c",
        "label": "Linear + Weight-Free + Point MLP",
        "short_label": "Weight-Free + MLP",
        "group": "Follow-Up (Running)",
        "status": "running",
        "fusion": "linear",
        "norm": "slots",
        "proj_mode": "none",
        "pt_update": True,
        "pt_mlp": True,
        "slot_sa": False,
        "slot_ffn": False,
        "slot_init": "learned",
        "mask_head": "sigmoid",
        "direct_mask_head": False,
        "layers": 3,
        "params_total": 11281162,
        "params_by_component": {"fuser": 937088, "slot": 8308234, "projectors": 2035840},
        "changes": {
            "fusion": "modified",
            "norm": "modified",
            "proj": "removed",
            "pt_update": "added",
            "pt_mlp": "added",
            "slot_sa": "removed",
            "slot_ffn": "removed",
            "slot_init": "unchanged",
            "mask_head": "unchanged",
        },
        "removed_items": ["Removed BiCo fuser", "Removed all Q/K/V/shared attention projection matrices", "Removed slot SA and slot FFN"],
        "added_items": ["Pairs pure weight-free cosine assignment with 2x Point MLP and sigmoid mask head"],
        "logic_summary": "Tests whether the attention projection matrix W can be removed completely once the nonlinear Point MLP and sigmoid mask head are present (11.28M = -70.7% vs. Baseline). Currently training on Slurm.",
        "equation_note": "S_{pi} = \\operatorname{softmax}_i(\\kappa\\,\\hat{x}_p \\cdot \\hat{s}_i), \\quad x_p^{\\ell+1} = \\operatorname{MLP}(\\operatorname{Norm}(x_p^{\\ell} + \\alpha S^{(1)} s^{\\ell+1}))",
    },
]

# Exact analytical 100K parameter counts verified against logged PyTorch builds
# (PartField 448d + Utonia 1386d, MPNet 768d, P_global hidden=1024, K=32)
PARAM_BUDGET_100K = [
    {
        "id": "100k_ref_7l_bico_detr",
        "label": "100K Ref: 7L BiCo + Slot-DETR (fused=1024)",
        "layers": 7,
        "fused_dim": 1024,
        "fuser": 12824780,
        "slot": 70321665,
        "projectors": 2669908,
        "total": 85816353,
        "role": "baseline",
    },
    {
        "id": "100k_3l_bico_detr",
        "label": "100K 3L BiCo + Slot-DETR (fused=1024)",
        "layers": 3,
        "fused_dim": 1024,
        "fuser": 12824780,
        "slot": 30941697,
        "projectors": 2669908,
        "total": 46436385,
        "role": "comparison",
    },
    {
        "id": "100k_7l_linear_sharedW_mlp",
        "label": "100K 7L Linear + Shared-W + Point MLP (Recommended)",
        "layers": 7,
        "fused_dim": 768,
        "fuser": 1412948,
        "slot": 21901846,
        "projectors": 2669908,
        "total": 25984702,
        "role": "recommended",
    },
    {
        "id": "100k_3l_linear_sharedW_mlp",
        "label": "100K 3L Linear + Shared-W + Point MLP",
        "layers": 3,
        "fused_dim": 768,
        "fuser": 1412948,
        "slot": 10077706,
        "projectors": 2669908,
        "total": 14160562,
        "role": "recommended_compact",
    },
    {
        "id": "100k_7l_linear_sharedW_mlp_sa",
        "label": "100K 7L Linear + Shared-W + Point MLP + SA (E9a-7L)",
        "layers": 7,
        "fused_dim": 768,
        "fuser": 1412948,
        "slot": 38449174,
        "projectors": 2669908,
        "total": 42532030,
        "role": "pending",
    },
    {
        "id": "100k_3l_linear_sharedW_mlp_sa",
        "label": "100K 3L Linear + Shared-W + Point MLP + SA (E9a-3L)",
        "layers": 3,
        "fused_dim": 768,
        "fuser": 1412948,
        "slot": 17169418,
        "projectors": 2669908,
        "total": 21252274,
        "role": "pending",
    },
    {
        "id": "100k_7l_bico_sharedW_mlp",
        "label": "100K 7L BiCo + Shared-W + Point MLP (E9b-7L)",
        "layers": 7,
        "fused_dim": 768,
        "fuser": 11896012,
        "slot": 21901846,
        "projectors": 2669908,
        "total": 36467766,
        "role": "pending",
    },
    {
        "id": "100k_3l_bico_sharedW_mlp",
        "label": "100K 3L BiCo + Shared-W + Point MLP (E9b-3L)",
        "layers": 3,
        "fused_dim": 768,
        "fuser": 11896012,
        "slot": 10077706,
        "projectors": 2669908,
        "total": 24643626,
        "role": "pending",
    },
    {
        "id": "100k_7l_bico_full_cats_ptupd",
        "label": "100K 7L BiCo + Full CATS Point Broadcast (E2a-7L)",
        "layers": 7,
        "fused_dim": 768,
        "fuser": 11896012,
        "slot": 67393656,
        "projectors": 2669908,
        "total": 81959576,
        "role": "comparison",
    },
    {
        "id": "100k_7l_bico_full_cats_mlp",
        "label": "100K 7L BiCo + Full CATS + Point MLP (E2b-7L)",
        "layers": 7,
        "fused_dim": 768,
        "fuser": 11896012,
        "slot": 83935608,
        "projectors": 2669908,
        "total": 98501528,
        "role": "max_label",
    },
]

# Active Slurm status notes (updated dynamically when re-running build_data.py)
RUNNING_STATUS = {
    "e9a_linear_cats_sharedW_mlp_selfattn": {"job_id": "284269", "node": "ccvl31", "progress": "Epoch 13 / 25", "last_loss": 0.5044},
    "e9b_bico_cats_sharedW_mlp": {"job_id": "284270", "node": "ccvl31", "progress": "Epoch 13 / 25", "last_loss": 0.4819},
    "e9c_linear_cats_weightfree_mlp": {"job_id": "284295", "node": "ccvl31", "progress": "Epoch 11 / 25", "last_loss": 0.5833},
}


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    latency_path = RECEIPTS_DIR / "latency_6000ada.json"
    latency = load_json(latency_path) if latency_path.exists() else {"hardware": None, "runs": {}}
    baseline_params = VARIANT_SPECS[0]["params_total"]

    variants_out: List[Dict[str, Any]] = []
    categories_auto: Dict[str, Dict[str, Dict[str, float]]] = {}
    categories_gt: Dict[str, Dict[str, Dict[str, float]]] = {}
    category_counts: Dict[str, int] = {}

    for spec in VARIANT_SPECS:
        rn = spec["run_name"]
        row = dict(spec)
        row["delta_params_pct"] = round((spec["params_total"] - baseline_params) / baseline_params * 100.0, 1)

        if spec["status"] == "completed":
            auto_p = RECEIPTS_DIR / f"{rn}_best_autoK.json"
            gt_p = RECEIPTS_DIR / f"{rn}_best_gtK.json"
            auto_d = load_json(auto_p)
            gt_d = load_json(gt_p)
            sa = auto_d["summary_by_dataset"]["partnet"]
            sg = gt_d["summary_by_dataset"]["partnet"]
            row["auto_k"] = {
                "unlabeled": round(float(sa["mean_miou_unlabeled"]), 4),
                "label_aware": round(float(sa["mean_miou_label_aware"]), 4),
                "label_relaxed": round(float(sa["mean_miou_label_relaxed"]), 4),
                "count": int(sa["count"]),
            }
            row["gt_k"] = {
                "unlabeled": round(float(sg["mean_miou_unlabeled"]), 4),
                "label_aware": round(float(sg["mean_miou_label_aware"]), 4),
                "label_relaxed": round(float(sg["mean_miou_label_relaxed"]), 4),
                "count": int(sg["count"]),
            }
            row["latency"] = latency["runs"].get(rn)

            for cat, stats in auto_d.get("summary_by_category", {}).items():
                key = cat.replace("partnet/", "")
                category_counts[key] = int(stats["count"])
                categories_auto.setdefault(key, {})[rn] = {
                    "unlabeled": round(float(stats["mean_miou_unlabeled"]), 4),
                    "label_aware": round(float(stats["mean_miou_label_aware"]), 4),
                    "label_relaxed": round(float(stats["mean_miou_label_relaxed"]), 4),
                }
            for cat, stats in gt_d.get("summary_by_category", {}).items():
                key = cat.replace("partnet/", "")
                categories_gt.setdefault(key, {})[rn] = {
                    "unlabeled": round(float(stats["mean_miou_unlabeled"]), 4),
                    "label_aware": round(float(stats["mean_miou_label_aware"]), 4),
                    "label_relaxed": round(float(stats["mean_miou_label_relaxed"]), 4),
                }
        else:
            row["auto_k"] = None
            row["gt_k"] = None
            row["latency"] = None
            row["running_info"] = RUNNING_STATUS.get(rn)

        variants_out.append(row)

    # Cross-regime reference models evaluated on the exact same 72 PartNet objects
    reference_models: List[Dict[str, Any]] = []
    paper_auto_p = RECEIPTS_DIR / "miou_lacosine_report.json"
    paper_gt_p = RECEIPTS_DIR / "miou_override.json"
    if paper_auto_p.exists() and paper_gt_p.exists():
        pa = load_json(paper_auto_p)["summary_by_dataset"]["partnet"]
        pg = load_json(paper_gt_p)["summary_by_dataset"]["partnet"]
        reference_models.append({
            "id": "paper_cvpr2026_align_parts",
            "label": "ALIGN-Parts (CVPR Findings 2026 Paper)",
            "source": "miou_lacosine_report.json / miou_override.json",
            "regime": "Multi-dataset",
            "backbone": "DINOv2 (768-d)",
            "resolution": "10K",
            "layers": 3,
            "params_total": 34045577,
            "auto_k": {
                "unlabeled": round(float(pa["mean_miou_unlabeled"]), 4),
                "label_aware": round(float(pa["mean_miou_label_aware"]), 4),
                "label_relaxed": round(float(pa["mean_miou_label_relaxed"]), 4),
                "count": int(pa["count"]),
            },
            "gt_k": {
                "unlabeled": round(float(pg["mean_miou_unlabeled"]), 4),
                "label_aware": round(float(pg["mean_miou_label_aware"]), 4),
                "label_relaxed": round(float(pg["mean_miou_label_relaxed"]), 4),
                "count": int(pg["count"]),
            },
            "timing_note": None,
        })

    all5_auto_p = RECEIPTS_DIR / "all5_100k_bico_7layer_best_autoK.json"
    all5_gt_p = RECEIPTS_DIR / "all5_100k_bico_7layer_best_gtK.json"
    all5_t_p = RECEIPTS_DIR / "all5_100k_l40s_timing.json"
    if all5_auto_p.exists() and all5_gt_p.exists():
        aa = load_json(all5_auto_p)["summary_by_dataset"]["partnet"]
        ag = load_json(all5_gt_p)["summary_by_dataset"]["partnet"]
        timing = load_json(all5_t_p) if all5_t_p.exists() else None
        reference_models.append({
            "id": "hf_all5_100k_bico_7layer",
            "label": "All-5 100K BiCo 7-Layer (HF epoch 88)",
            "source": "jhu-ccvl/slot-detr-all5-100k-bico-7layer",
            "regime": "Multi-dataset (all-5)",
            "backbone": "Utonia 1386-d (geom-only)",
            "resolution": "100K train / 10K eval",
            "layers": 7,
            "params_total": 85816353,
            "auto_k": {
                "unlabeled": round(float(aa["mean_miou_unlabeled"]), 4),
                "label_aware": round(float(aa["mean_miou_label_aware"]), 4),
                "label_relaxed": round(float(aa["mean_miou_label_relaxed"]), 4),
                "count": int(aa["count"]),
            },
            "gt_k": {
                "unlabeled": round(float(ag["mean_miou_unlabeled"]), 4),
                "label_aware": round(float(ag["mean_miou_label_aware"]), 4),
                "label_relaxed": round(float(ag["mean_miou_label_relaxed"]), 4),
                "count": int(ag["count"]),
            },
            "timing_note": (
                f"{timing['mean_ms']:.1f} ms (fuser {timing['fuser_ms']:.1f}, slot {timing['slot_ms']:.1f}), "
                f"{timing['peak_vram_mb']:.0f} MB on A100 MIG 3g.40gb"
                if timing
                else None
            ),
            "timing": timing,
        })

    payload = {
        "generated_at": "2026-12-29",
        "dataset": {
            "name": "PartNet (10K points)",
            "train_objects": 32141,
            "test_objects": 72,
            "num_categories": len(category_counts),
            "semantic_encoder": "DINOv2 (768-d)",
            "geometric_encoder": "PartField (448-d)",
            "text_encoder": "MPNet (768-d)",
            "epochs": 25,
            "layers": 3,
            "num_slots": 32,
        },
        "latency_hardware": latency.get("hardware"),
        "reference_models": reference_models,
        "variants": variants_out,
        "categories": {
            "counts": dict(sorted(category_counts.items())),
            "auto_k": dict(sorted(categories_auto.items())),
            "gt_k": dict(sorted(categories_gt.items())),
        },
        "param_budget_100k": PARAM_BUDGET_100K,
    }

    out_path = DATA_OUT / "ablation_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(variants_out)} variants, {len(category_counts)} categories)")

    src_manifest = RECEIPTS_DIR / "gallery_manifest.json"
    if src_manifest.exists():
        dst_manifest = DATA_OUT / "gallery_manifest.json"
        shutil.copy2(src_manifest, dst_manifest)
        print(f"Copied {dst_manifest}")


if __name__ == "__main__":
    main()
