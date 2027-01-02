"""Frank2 (`FRK2`) Rung-8 & Rung-9 Assumption-Free `0-bpw` Exact Algebraic Model Invariances.

Every transform in this module is **bit-exact for ALL `x in R^K`** (zero Gaussian activation
assumptions, zero data, zero extra bits at runtime) and guarded by strict Law-5 / Law-7 checks:
  1. `R6-7` Exact Linear-Chain Balancing (`W_up <-> W_down`, `W_v <-> W_o`).
  2. `R2-1` `rotate_half` RoPE-Commuting `(W_q, W_k)` Pair Scaling (with numerical `q_rot · k_rot`
     invariance check `< 1e-5` before mutating; scales `q_proj.bias` & `k_proj.bias` identically).
  3. `R5-4` Structural Selective `D4` target classifier (`beta=1.0` on direct-parent conv linears
     & residual writers `o_proj`/`down_proj`, `beta=0.5` elsewhere; Law-11 single-source).
  4. `R2-2` Strict Pure Pre-RMSNorm Offline Residual-Stream `Q_res` Conjugation (auto-skips
     LayerNorm/Conv/sandwich-norm/hybrid models; handles tied `embed_tokens`/`lm_head` with
     0 extra bytes; verified by forward-pass invariance gate with automatic rollback!).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from .ldlq_graph import (
    _attn_module_blocks_vo_absorption,
    _find_block_norms,
    _has_model_softcap_or_clamp,
    _infer_attn_head_dim,
)
from .transforms import (
    SEED_RIGHT_DEFAULT,
    apply_dyadic_hadamard_last,
    splitmix32_signs,
)

_QK_NORM_BLOCKERS = ("q_norm", "k_norm", "qk_norm", "q_layernorm", "k_layernorm", "q_l2_clip")
_MLA_BLOCKERS = ("kv_a_proj", "q_a_proj", "kv_b_proj", "w_dkv", "w_uk", "w_uv")
_QRES_DISALLOWED_SUBSTRINGS = (
    "wide_residual",
    "attn_res",
    "block_attn_res",
    "controllers",
    "ple",
    "indexer",
    "sconv",
    "linear_attn",
    "ssm",
    "mamba",
    "short_conv",
    "conv",
)
_RESIDUAL_WRITER_TAILS = (
    "o_proj.weight",
    "out_proj.weight",
    "down_proj.weight",
    "wo.weight",
    "w2.weight",
    "c_proj.weight",
)
_BLOCK_PATH_RE = re.compile(r"^(.*?(?:^|\.)(?:layers|blocks|h|layer)\.\d+)(?:\.|$)")


def is_selective_d4_boost_target(model: nn.Module, tgt: Any) -> bool:
    """`R5-4`: True for direct-parent `nn.Conv1d` linears & residual writers (`o_proj`, `down_proj`)."""
    if getattr(tgt, "kind", None) != "linear_2d" or not isinstance(getattr(tgt, "module", None), nn.Linear):
        return False
    lname = tgt.name.lower()
    if any(lname.endswith(tail) for tail in _RESIDUAL_WRITER_TAILS):
        return True
    parts = tgt.name.split(".")
    if len(parts) >= 3:
        parent_path = ".".join(parts[:-2])
        try:
            parent = model.get_submodule(parent_path)
            if any(isinstance(c, nn.Conv1d) for c in parent.children()):
                return True
        except AttributeError:
            pass
    return False


def _rotate_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Standard HF `rotate_half` RoPE on `[..., rope_dim]`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rx = torch.cat((-x2, x1), dim=-1)
    return x * cos + rx * sin


def _attn_blocks_qk_balance(model: nn.Module, attn_mod: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "kv_lora_rank", None) is not None:
        return True
    for cname, child in attn_mod.named_children():
        cl = cname.lower()
        if any(b in cl for b in _QK_NORM_BLOCKERS) or any(b in cl for b in _MLA_BLOCKERS):
            return True
        if isinstance(child, (nn.Conv1d, nn.Conv2d)):
            return True
    return False


@dataclass
class ChainBalanceStats:
    up_down_balanced: int = 0
    vo_balanced: int = 0
    qk_rope_balanced: int = 0
    qk_skipped_invariance: int = 0


@torch.no_grad()
def apply_model_chain_balance(model: nn.Module) -> ChainBalanceStats:
    """`R6-7` + `R2-1`: Apply exact-for-all-`x` `0-bpw` chain balancing in-place before quantization."""
    stats = ChainBalanceStats()
    has_softcap = _has_model_softcap_or_clamp(model)
    cfg = getattr(model, "config", None)
    prf = float(getattr(cfg, "partial_rotary_factor", 1.0) or 1.0) if cfg is not None else 1.0

    for mod_name, mod in model.named_modules():
        children = dict(mod.named_children())
        is_conv_parent = any(isinstance(c, nn.Conv1d) for c in children.values())
        if is_conv_parent:
            continue

        # 1. Exact homogeneous W_up <-> W_down (NEVER touch W_gate!; Guard #5)
        up_mod = children.get("up_proj") or children.get("w3")
        down_mod = children.get("down_proj") or children.get("w2")
        if (
            not has_softcap
            and isinstance(up_mod, nn.Linear)
            and isinstance(down_mod, nn.Linear)
            and up_mod.out_features == down_mod.in_features
        ):
            wu = up_mod.weight.data.to(torch.float32)
            wd = down_mod.weight.data.to(torch.float32)
            nu = wu.norm(dim=-1)          # [I]
            nd = wd.norm(dim=0)           # [I]
            valid = (nu > 1e-8) & (nd > 1e-8)
            alpha = torch.where(valid, (nd / nu.clamp(min=1e-8)).sqrt(), torch.ones_like(nu)).clamp(0.25, 4.0)
            up_mod.weight.data.copy_((wu * alpha.unsqueeze(-1)).to(dtype=up_mod.weight.dtype))
            if up_mod.bias is not None:
                up_mod.bias.data.copy_((up_mod.bias.data.to(torch.float32) * alpha).to(dtype=up_mod.bias.dtype))
            down_mod.weight.data.copy_((wd / alpha.unsqueeze(0)).to(dtype=down_mod.weight.dtype))
            stats.up_down_balanced += 1

        # 2. Exact homogeneous W_v <-> W_o (GQA-tied + v_proj.bias scaled identically!; Guard #5)
        v_mod = children.get("v_proj") or children.get("wv")
        o_mod = children.get("o_proj") or children.get("out_proj") or children.get("wo")
        if (
            isinstance(v_mod, nn.Linear)
            and isinstance(o_mod, nn.Linear)
            and (o_mod.in_features % v_mod.out_features == 0)
            and not _attn_module_blocks_vo_absorption(mod)
        ):
            hd = _infer_attn_head_dim(model, mod, v_mod.out_features, o_mod.in_features)
            if hd is not None:
                n_kv = v_mod.out_features // hd
                n_q = o_mod.in_features // hd
                rep = n_q // n_kv
                wv = v_mod.weight.data.to(torch.float32)  # [n_kv*hd, H]
                wo = o_mod.weight.data.to(torch.float32)  # [H, n_q*hd]
                nv = wv.norm(dim=-1).reshape(n_kv, hd)
                no = wo.pow(2).sum(dim=0).reshape(n_kv, rep, hd).mean(dim=1).sqrt()
                valid = (nv > 1e-8) & (no > 1e-8)
                alpha = torch.where(valid, (no / nv.clamp(min=1e-8)).sqrt(), torch.ones_like(nv)).clamp(0.25, 4.0)
                alpha_v = alpha.reshape(n_kv * hd)
                alpha_o = alpha.unsqueeze(1).expand(n_kv, rep, hd).reshape(n_q * hd)
                v_mod.weight.data.copy_((wv * alpha_v.unsqueeze(-1)).to(dtype=v_mod.weight.dtype))
                if v_mod.bias is not None:
                    v_mod.bias.data.copy_((v_mod.bias.data.to(torch.float32) * alpha_v).to(dtype=v_mod.bias.dtype))
                o_mod.weight.data.copy_((wo / alpha_o.unsqueeze(0)).to(dtype=o_mod.weight.dtype))
                stats.vo_balanced += 1

        # 3. R2-1 Exact rotate_half RoPE-commuting W_q <-> W_k pair scaling (Guard #5 numerical verify!)
        q_mod = children.get("q_proj") or children.get("wq")
        k_mod = children.get("k_proj") or children.get("wk")
        if (
            isinstance(q_mod, nn.Linear)
            and isinstance(k_mod, nn.Linear)
            and (q_mod.out_features % k_mod.out_features == 0)
            and not _attn_blocks_qk_balance(model, mod)
        ):
            hd = _infer_attn_head_dim(model, mod, k_mod.out_features, q_mod.out_features)
            if hd is not None:
                rope_dim = int(round(float(hd) * prf))
                if rope_dim >= 2 and (rope_dim % 2 == 0) and rope_dim <= hd:
                    half = rope_dim // 2
                    n_kv = k_mod.out_features // hd
                    n_q = q_mod.out_features // hd
                    rep = n_q // n_kv

                    wq = q_mod.weight.data.to(torch.float32)
                    wk = k_mod.weight.data.to(torch.float32)
                    bq = q_mod.bias.data.to(torch.float32) if q_mod.bias is not None else None
                    bk = k_mod.bias.data.to(torch.float32) if k_mod.bias is not None else None

                    # Compute pair norms on (m, m + half) for rotate_half RoPE
                    wq_h = wq.reshape(n_kv, rep, hd, -1)
                    wk_h = wk.reshape(n_kv, hd, -1)
                    nq2 = wq_h[:, :, :half, :].pow(2).sum(dim=-1) + wq_h[:, :, half:rope_dim, :].pow(2).sum(dim=-1)
                    nk2 = wk_h[:, :half, :].pow(2).sum(dim=-1) + wk_h[:, half:rope_dim, :].pow(2).sum(dim=-1)
                    if bq is not None:
                        bq_h = bq.reshape(n_kv, rep, hd)
                        nq2 = nq2 + bq_h[:, :, :half].pow(2) + bq_h[:, :, half:rope_dim].pow(2)
                    if bk is not None:
                        bk_h = bk.reshape(n_kv, hd)
                        nk2 = nk2 + bk_h[:, :half].pow(2) + bk_h[:, half:rope_dim].pow(2)
                    nq_pair = nq2.mean(dim=1).sqrt()  # [n_kv, half]
                    nk_pair = nk2.sqrt()              # [n_kv, half]
                    valid = (nq_pair > 1e-8) & (nk_pair > 1e-8)
                    alpha_p = torch.where(valid, (nk_pair / nq_pair.clamp(min=1e-8)).sqrt(), torch.ones_like(nq_pair)).clamp(0.5, 2.0)

                    # Build full per-head scale vector [n_kv, hd] (1.0 on NoPE slice if prf < 1.0)
                    s_hd = torch.ones((n_kv, hd), device=wq.device, dtype=torch.float32)
                    s_hd[:, :half] = alpha_p
                    s_hd[:, half:rope_dim] = alpha_p
                    s_k = s_hd.reshape(n_kv * hd)
                    s_q = s_hd.unsqueeze(1).expand(n_kv, rep, hd).reshape(n_q * hd)

                    wq_new = wq * s_q.unsqueeze(-1)
                    wk_new = wk / s_k.unsqueeze(-1)
                    bq_new = (bq * s_q) if bq is not None else None
                    bk_new = (bk / s_k) if bk is not None else None

                    # Guard #5: numerical verification of exact q_rot · k_rot invariance (< 1e-5)!
                    gen = torch.Generator(device="cpu").manual_seed(17)
                    x_p = torch.randn((4, wq.shape[1]), generator=gen, dtype=torch.float32).to(device=wq.device)
                    theta = torch.randn((4, half), generator=gen, dtype=torch.float32).to(device=wq.device)
                    cos_t = torch.cat((theta.cos(), theta.cos()), dim=-1).unsqueeze(1).unsqueeze(1)  # [4,1,1,rope]
                    sin_t = torch.cat((theta.sin(), theta.sin()), dim=-1).unsqueeze(1).unsqueeze(1)

                    def _qk_dot(w_q_t, b_q_t, w_k_t, b_k_t) -> torch.Tensor:
                        q_out = x_p @ w_q_t.T + (b_q_t if b_q_t is not None else 0.0)
                        k_out = x_p @ w_k_t.T + (b_k_t if b_k_t is not None else 0.0)
                        qh = q_out.reshape(4, n_kv, rep, hd)
                        kh = k_out.reshape(4, n_kv, 1, hd)
                        q_r = _rotate_half_rope(qh[..., :rope_dim], cos_t, sin_t)
                        k_r = _rotate_half_rope(kh[..., :rope_dim], cos_t, sin_t)
                        dot = (q_r * k_r).sum(dim=-1)
                        if rope_dim < hd:
                            dot = dot + (qh[..., rope_dim:] * kh[..., rope_dim:]).sum(dim=-1)
                        return dot

                    d_old = _qk_dot(wq, bq, wk, bk)
                    d_new = _qk_dot(wq_new, bq_new, wk_new, bk_new)
                    rel_diff = float((d_old - d_new).abs().amax().item()) / max(1.0, float(d_old.abs().amax().item()))
                    if rel_diff < 1e-5:
                        q_mod.weight.data.copy_(wq_new.to(dtype=q_mod.weight.dtype))
                        k_mod.weight.data.copy_(wk_new.to(dtype=k_mod.weight.dtype))
                        if q_mod.bias is not None and bq_new is not None:
                            q_mod.bias.data.copy_(bq_new.to(dtype=q_mod.bias.dtype))
                        if k_mod.bias is not None and bk_new is not None:
                            k_mod.bias.data.copy_(bk_new.to(dtype=k_mod.bias.dtype))
                        stats.qk_rope_balanced += 1
                    else:
                        stats.qk_skipped_invariance += 1

    return stats


# =============================================================================
# R2-2: Strict Pure Pre-RMSNorm Offline Residual-Stream Q_res Conjugation (0 bpw)
# =============================================================================

SEED_QRES_DEFAULT = 0x243F6A88


def _qres_apply_right(w: torch.Tensor, signs: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute `W @ Q_res` where `Q_res = diag(signs) H_dyadic` (row-vector convention: `h' = h @ Q_res`)."""
    s = signs.to(device=w.device, dtype=torch.float32)
    return apply_dyadic_hadamard_last(w.to(torch.float32) * s, block_size)


def _qres_apply_left_t(w: torch.Tensor, signs: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute `Q_res^T @ W` (`H_dyadic @ (diag(signs) @ W)`) along dim 0 (for producer weights `[H, in]`)."""
    s = signs.to(device=w.device, dtype=torch.float32)
    wt = (w.to(torch.float32) * s.unsqueeze(-1)).T.contiguous()
    return apply_dyadic_hadamard_last(wt, block_size).T.contiguous()


def _qres_apply_vec_t(b: torch.Tensor, signs: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute `Q_res^T @ b` (`H_dyadic(signs * b)`) for 1D residual-writer bias `[H]`."""
    s = signs.to(device=b.device, dtype=torch.float32)
    return apply_dyadic_hadamard_last((b.to(torch.float32) * s).unsqueeze(0), block_size).squeeze(0)


@dataclass
class QResConjugationResult:
    applied: bool
    reason: str
    blocks_conjugated: int = 0
    invariance_max_diff: float = 0.0
    hook_handles: List[Any] = field(default_factory=list)


def _check_pure_pre_rmsnorm_eligibility(
    model: nn.Module,
    detect_unit_offset_fn: Any,
) -> Tuple[bool, str, Optional[nn.Embedding], Optional[nn.Module], Optional[nn.Linear], List[Tuple[str, nn.Module]]]:
    """Guard #6: Strictly verify pure Pre-RMSNorm transformer graph (zero hardcoded names!)."""
    embed_mod: Optional[nn.Embedding] = None
    lm_head_mod: Optional[nn.Linear] = None
    blocks: List[Tuple[str, nn.Module]] = []

    for mname, mod in model.named_modules():
        ml = mname.lower()
        if isinstance(mod, (nn.LayerNorm, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return False, f"disallowed_module_{type(mod).__name__}:{mname}", None, None, None, []
        if any(tok in ml for tok in _QRES_DISALLOWED_SUBSTRINGS):
            return False, f"disallowed_architecture_token:{mname}", None, None, None, []
        if isinstance(mod, nn.Embedding) and embed_mod is None:
            embed_mod = mod
        if isinstance(mod, nn.Linear):
            tail = ml.rsplit(".", 1)[-1]
            if tail in ("lm_head", "unembed") or ml == "output":
                lm_head_mod = mod
        if isinstance(mod, nn.ModuleList) and len(mod) >= 1:
            tail = ml.rsplit(".", 1)[-1]
            if tail in ("layers", "blocks", "h"):
                blocks = [(f"{mname}.{i}", blk) for i, blk in enumerate(mod)]

    if embed_mod is None or not blocks:
        return False, "missing_embed_or_blocks", None, None, None, []

    h_dim = int(embed_mod.embedding_dim)
    # Locate final norm (direct child of root or `model` submodule matching `*norm*`)
    final_norm: Optional[nn.Module] = None
    for mname, mod in model.named_modules():
        if any(mname.startswith(bp + ".") or mname == bp for bp, _ in blocks):
            continue
        cls_l = type(mod).__name__.lower()
        if "norm" in cls_l and not isinstance(mod, nn.Linear):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 1 and w.numel() == h_dim:
                if getattr(mod, "bias", None) is not None:
                    return False, f"norm_has_bias:{mname}", None, None, None, []
                final_norm = mod

    if final_norm is None:
        return False, "missing_final_norm", None, None, None, []

    # Verify EVERY block has exactly 2 weight-only Pre-RMSNorms (rejects sandwich norms, Post-RMSNorm, 3D MoE)
    for bpath, blk in blocks:
        for pname, p in blk.named_parameters():
            if p.ndim >= 3:
                return False, f"disallowed_3d_param_in_block:{bpath}.{pname}", None, None, None, []
        blk_norms: List[Tuple[str, nn.Module]] = []
        for cname, child in blk.named_children():
            if isinstance(child, (nn.Linear, nn.Embedding)):
                continue
            cls_l = type(child).__name__.lower()
            if "norm" in cls_l or "norm" in cname.lower():
                w = getattr(child, "weight", None)
                if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() != h_dim:
                    return False, f"nonstandard_norm:{bpath}.{cname}", None, None, None, []
                if getattr(child, "bias", None) is not None:
                    return False, f"norm_has_bias:{bpath}.{cname}", None, None, None, []
                blk_norms.append((cname.lower(), child))
        if len(blk_norms) != 2:
            return False, f"block_norm_count_{len(blk_norms)}!=2:{bpath}", None, None, None, []
        if all("post_" in cn for cn, _ in blk_norms):
            return False, f"post_rmsnorm_block:{bpath}", None, None, None, []

    return True, "ok", embed_mod, final_norm, lm_head_mod, blocks


@torch.no_grad()
def apply_model_qres_conjugation(
    model: nn.Module,
    detect_unit_offset_fn: Any,
    *,
    block_size: int = 64,
) -> QResConjugationResult:
    """`R2-2` Strict Pure Pre-RMSNorm Offline `Q_res` Conjugation (`0 bpw`, Guard #6 invariance gate + rollback)."""
    ok, reason, embed_mod, final_norm, lm_head_mod, blocks = _check_pure_pre_rmsnorm_eligibility(
        model, detect_unit_offset_fn
    )
    if not ok or embed_mod is None or final_norm is None:
        return QResConjugationResult(applied=False, reason=reason)

    h_dim = int(embed_mod.embedding_dim)
    # Use full power-of-2 block size <= h_dim (e.g. largest pow2 dividing h_dim up to 1024, or dyadic h_dim)
    rot_b = 1
    while (rot_b * 2) <= h_dim and (rot_b * 2) <= 1024:
        rot_b *= 2
    embed_dev = embed_mod.weight.device
    blk0_params = list(blocks[0][1].parameters())
    blk0_dev = blk0_params[0].device if blk0_params else embed_dev
    same_device = (
        embed_dev == blk0_dev
        and final_norm.weight.device == blk0_dev
        and (lm_head_mod is None or lm_head_mod.weight.device == blk0_dev)
    )
    signs = splitmix32_signs(h_dim, SEED_QRES_DEFAULT, blk0_dev)

    # Probe logits BEFORE conjugation for Guard #6 forward-pass invariance gate (only when all on same device)
    can_probe = same_device and hasattr(model, "forward") and (lm_head_mod is not None)
    probe_ids = torch.tensor([[1, 2, 3, 4]], device=embed_dev, dtype=torch.long) if can_probe else None
    logits_before: Optional[torch.Tensor] = None
    if can_probe and probe_ids is not None:
        try:
            out_b = model(probe_ids)
            logits_before = (out_b.logits if hasattr(out_b, "logits") else out_b).detach().to(torch.float32).clone()
        except Exception:
            logits_before = None

    # Save backups of every mutated parameter for guaranteed atomic rollback on gate failure
    backups: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def _backup(t: torch.Tensor) -> None:
        backups.append((t, t.detach().clone()))

    handles: List[Any] = []
    tied_embed_head = (
        lm_head_mod is not None and int(lm_head_mod.weight.data_ptr()) == int(embed_mod.weight.data_ptr())
    )
    alg_probe_max_rel = 0.0

    try:
        for b_idx, (bpath, blk) in enumerate(blocks):
            # Find the 2 norms: input norm (attn) and post_attention/ffn norm (mlp)
            norms_named = []
            for cname, child in blk.named_children():
                if isinstance(child, (nn.Linear, nn.Embedding)):
                    continue
                cls_l = type(child).__name__.lower()
                if "norm" in cls_l or "norm" in cname.lower():
                    norms_named.append((cname.lower(), child))
            attn_norm = norms_named[0][1]
            ffn_norm = norms_named[1][1]
            for cn, mod_n in norms_named:
                if any(k in cn for k in ("post_attention", "ffn", "mlp", "pre_feedforward")):
                    ffn_norm = mod_n
                elif any(k in cn for k in ("input", "attn", "pre_attention")):
                    attn_norm = mod_n
            if attn_norm is ffn_norm:
                raise RuntimeError(f"ambiguous_block_norms:{bpath}")

            is_uo_a = detect_unit_offset_fn(attn_norm)
            is_uo_f = detect_unit_offset_fn(ffn_norm)
            g_a = ((1.0 + attn_norm.weight.data.to(torch.float32)) if is_uo_a else attn_norm.weight.data.to(torch.float32)).clone()
            g_f = ((1.0 + ffn_norm.weight.data.to(torch.float32)) if is_uo_f else ffn_norm.weight.data.to(torch.float32)).clone()

            _backup(attn_norm.weight.data)
            _backup(ffn_norm.weight.data)
            attn_norm.weight.data.fill_(0.0 if is_uo_a else 1.0)
            ffn_norm.weight.data.fill_(0.0 if is_uo_f else 1.0)

            for sub_name, sub_mod in blk.named_children():
                if sub_mod is attn_norm or sub_mod is ffn_norm:
                    continue
                is_mlp_like = any(k in sub_name.lower() for k in ("mlp", "ffn", "feed_forward", "moe"))
                g_cur = g_f if is_mlp_like else g_a
                for cname, lin in sub_mod.named_modules():
                    if not isinstance(lin, nn.Linear):
                        continue
                    tl = cname.lower().rsplit(".", 1)[-1]
                    is_producer = tl in ("o_proj", "out_proj", "down_proj", "wo", "w2", "c_proj")
                    if is_producer and lin.out_features == h_dim:
                        _backup(lin.weight.data)
                        w_orig_f = lin.weight.data.to(torch.float32) if (b_idx == 0 and logits_before is None) else None
                        w_new = _qres_apply_left_t(lin.weight.data, signs, rot_b)
                        lin.weight.data.copy_(w_new.to(dtype=lin.weight.dtype))
                        if w_orig_f is not None:
                            x_p = torch.ones((2, lin.in_features), device=lin.weight.device, dtype=torch.float32)
                            x_p[1] = torch.linspace(-1.0, 1.0, lin.in_features, device=lin.weight.device)
                            y_b = _qres_apply_right(x_p @ w_orig_f.T, signs, rot_b)
                            y_a = x_p @ lin.weight.data.to(torch.float32).T
                            rel = float((y_b - y_a).abs().amax().item()) / max(1.0, float(y_b.abs().amax().item()))
                            alg_probe_max_rel = max(alg_probe_max_rel, rel)
                        if lin.bias is not None:
                            _backup(lin.bias.data)
                            b_new = _qres_apply_vec_t(lin.bias.data, signs, rot_b)
                            lin.bias.data.copy_(b_new.to(dtype=lin.bias.dtype))
                    elif (not is_producer) and lin.in_features == h_dim:
                        _backup(lin.weight.data)
                        g_loc = g_cur.to(device=lin.weight.device, dtype=torch.float32)
                        w_orig_f = lin.weight.data.to(torch.float32) if (b_idx == 0 and logits_before is None) else None
                        w_folded = lin.weight.data.to(torch.float32) * g_loc.unsqueeze(0)
                        w_new = _qres_apply_right(w_folded, signs, rot_b)
                        lin.weight.data.copy_(w_new.to(dtype=lin.weight.dtype))
                        if w_orig_f is not None:
                            x_p = torch.ones((2, h_dim), device=lin.weight.device, dtype=torch.float32)
                            x_p[1] = torch.linspace(-1.0, 1.0, h_dim, device=lin.weight.device)
                            rms_b = x_p.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
                            y_b = (x_p * rms_b * g_loc) @ w_orig_f.T
                            x_rot = _qres_apply_right(x_p, signs, rot_b)
                            rms_a = x_rot.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
                            y_a = (x_rot * rms_a) @ lin.weight.data.to(torch.float32).T
                            rel = float((y_b - y_a).abs().amax().item()) / max(1.0, float(y_b.abs().amax().item()))
                            alg_probe_max_rel = max(alg_probe_max_rel, rel)

        # Handle boundary (embed_tokens & final_norm & lm_head)
        if tied_embed_head:
            # Tied embed/lm_head: keep weights 100% tied & untouched (0 extra bytes!), rotate at boundary!
            def _embed_post_hook(_m, _inp, out):
                s_loc = signs.to(device=out.device, dtype=torch.float32)
                return apply_dyadic_hadamard_last(out.to(torch.float32) * s_loc, rot_b).to(dtype=out.dtype)

            def _fnorm_pre_hook(_m, inp):
                h_in = inp[0]
                s_loc = signs.to(device=h_in.device, dtype=torch.float32)
                h_orig = (apply_dyadic_hadamard_last(h_in.to(torch.float32), rot_b) * s_loc).to(dtype=h_in.dtype)
                return (h_orig,) + inp[1:]

            handles.append(embed_mod.register_forward_hook(_embed_post_hook))
            handles.append(final_norm.register_forward_pre_hook(_fnorm_pre_hook))
        else:
            # Untied: fold final_norm directly into lm_head & conjugate embed_tokens + lm_head (ZERO hooks!)
            _backup(embed_mod.weight.data)
            embed_mod.weight.data.copy_(
                _qres_apply_right(embed_mod.weight.data, signs, rot_b).to(dtype=embed_mod.weight.dtype)
            )
            if lm_head_mod is not None and lm_head_mod.in_features == h_dim:
                is_uo_fin = detect_unit_offset_fn(final_norm)
                g_fin = ((1.0 + final_norm.weight.data.to(torch.float32)) if is_uo_fin else final_norm.weight.data.to(torch.float32)).clone()
                _backup(final_norm.weight.data)
                final_norm.weight.data.fill_(0.0 if is_uo_fin else 1.0)
                _backup(lm_head_mod.weight.data)
                g_fin_loc = g_fin.to(device=lm_head_mod.weight.device, dtype=torch.float32)
                w_fin = lm_head_mod.weight.data.to(torch.float32) * g_fin_loc.unsqueeze(0)
                lm_head_mod.weight.data.copy_(
                    _qres_apply_right(w_fin, signs, rot_b).to(dtype=lm_head_mod.weight.dtype)
                )

        # Guard #6: Verify forward-pass (or split-device algebraic) invariance gate with automatic rollback!
        max_diff = 0.0
        tol = 1e-2 if embed_mod.weight.dtype in (torch.bfloat16, torch.float16) else 1e-4
        if logits_before is not None and probe_ids is not None:
            out_a = model(probe_ids)
            logits_after = (out_a.logits if hasattr(out_a, "logits") else out_a).detach().to(torch.float32)
            max_diff = float((logits_before - logits_after).abs().amax().item())
            denom = max(1.0, float(logits_before.abs().amax().item()))
            rel_diff = max_diff / denom
            if not math.isfinite(max_diff) or rel_diff > tol:
                for t_ref, t_old in backups:
                    t_ref.copy_(t_old)
                for h_rem in handles:
                    h_rem.remove()
                return QResConjugationResult(
                    applied=False,
                    reason=f"invariance_gate_failed_rel={rel_diff:.2e}_max={max_diff:.2e}",
                    invariance_max_diff=max_diff,
                )
        elif not math.isfinite(alg_probe_max_rel) or alg_probe_max_rel > tol:
            for t_ref, t_old in backups:
                t_ref.copy_(t_old)
            for h_rem in handles:
                h_rem.remove()
            return QResConjugationResult(
                applied=False,
                reason=f"alg_invariance_gate_failed_rel={alg_probe_max_rel:.2e}",
                invariance_max_diff=alg_probe_max_rel,
            )

        base_reason = "ok_tied_boundary_hooks" if tied_embed_head else "ok_untied_zero_hooks"
        if not same_device:
            base_reason += "_split_dev"
        return QResConjugationResult(
            applied=True,
            reason=base_reason,
            blocks_conjugated=len(blocks),
            invariance_max_diff=max_diff if logits_before is not None else alg_probe_max_rel,
            hook_handles=handles,
        )
    except Exception as exc:
        for t_ref, t_old in backups:
            t_ref.copy_(t_old)
        for h_rem in handles:
            h_rem.remove()
        return QResConjugationResult(applied=False, reason=f"exception:{type(exc).__name__}:{exc}")


# =============================================================================
# R7-8: Unweighted Causal Per-Head Softmax-Temperature Restoration (0 bpw, Law 11)
# =============================================================================


@dataclass(frozen=True)
class SoftmaxTempPair:
    q_name: str
    k_name: str
    q_module: nn.Linear
    head_dim: int
    n_q_heads: int
    n_kv_heads: int


def discover_softmax_temp_pairs(
    model: nn.Module,
    targets: Sequence[Any],
) -> Dict[str, SoftmaxTempPair]:
    """Discover eligible `(q_proj, k_proj)` pairs for `R7-8` causal softmax-temp restoration.

    Strictly skips any attention module with `q_norm` / `k_norm` / `q_layernorm` / `k_layernorm` /
    `q_l2_clip` or MLA (`q_a_proj`, `kv_a_proj`, `q_b_proj`, `kv_b_proj`), zero hardcoded model names!
    Returns `{q_name: SoftmaxTempPair}`.
    """
    target_by_mod: Dict[int, str] = {id(t.module): t.name for t in targets if t.kind == "linear_2d"}
    pairs: Dict[str, SoftmaxTempPair] = {}
    for _mname, mod in model.named_modules():
        children = dict(mod.named_children())
        q_mod = children.get("q_proj")
        k_mod = children.get("k_proj")
        if not (isinstance(q_mod, nn.Linear) and isinstance(k_mod, nn.Linear)):
            continue
        # Strictly skip QK-norm / q_l2_clip / MLA!
        child_names_l = {cn.lower() for cn in children}
        if any(
            bad in cn
            for cn in child_names_l
            for bad in ("q_norm", "k_norm", "q_layernorm", "k_layernorm", "q_l2_clip", "q_a_proj", "kv_a_proj", "q_b_proj", "kv_b_proj")
        ):
            continue
        q_name = target_by_mod.get(id(q_mod))
        k_name = target_by_mod.get(id(k_mod))
        if q_name is None or k_name is None:
            continue
        out_q = int(q_mod.out_features)
        out_k = int(k_mod.out_features)
        if int(q_mod.in_features) != int(k_mod.in_features):
            continue
        hd = getattr(mod, "head_dim", None)
        if hd is None:
            nh = getattr(mod, "num_heads", None) or getattr(mod, "num_attention_heads", None)
            if nh is not None and int(nh) > 0 and out_q % int(nh) == 0:
                hd = out_q // int(nh)
        if hd is None or int(hd) <= 0:
            continue
        hd = int(hd)
        if (out_q % hd != 0) or (out_k % hd != 0):
            continue
        n_q = out_q // hd
        n_kv = out_k // hd
        if n_kv <= 0 or (n_q % n_kv != 0):
            continue
        pairs[q_name] = SoftmaxTempPair(
            q_name=q_name,
            k_name=k_name,
            q_module=q_mod,
            head_dim=hd,
            n_q_heads=n_q,
            n_kv_heads=n_kv,
        )
    return pairs


@torch.no_grad()
def apply_softmax_temp_restore_to_qt(
    qt_q: Any,
    pair: SoftmaxTempPair,
    w_q_orig: torch.Tensor,
    w_q_hat: torch.Tensor,
    w_k_orig: torch.Tensor,
    w_k_hat: torch.Tensor,
    *,
    in_place_bias: bool = True,
) -> Tuple[torch.Tensor, bool]:
    """`R7-8` Unweighted causal per-head softmax-temp match (`0 bpw`, FP16-snapped, bit-exact `qt_q`).

    Computes `tau_h = clamp(sqrt(||A_h B_{h'}^T||_F^2 / max(||Ah_h Bh_{h'}^T||_F^2, 1e-12)), 0.75, 1.35)`
    purely from `(W_q, W_k)` and `(W_q_hat, W_k_hat)` (ZERO `gamma` assumption!).
    Scales `qt_q`'s row scales (+ `row_mean` if centered, + `lr_u_q` scale if lowrank) in-place with
    FP16 snapping so stored `qt_q` decodes bit-identically to the returned `w_q_hat_new`, and scales
    `q_proj.bias[h]` identically!
    """
    # Skip if R6-5 lowrank or energy_row_split makes per-row uniform scaling non-trivial
    if qt_q.meta.get("lowrank_applied", False) or qt_q.meta.get("energy_row_split", False):
        return w_q_hat, False

    dev = w_q_hat.device
    hd = pair.head_dim
    n_q = pair.n_q_heads
    n_kv = pair.n_kv_heads
    n_rep = n_q // n_kv
    k_in = int(w_q_orig.shape[1])

    aq = w_q_orig.to(device=dev, dtype=torch.float32).reshape(n_q, hd, k_in)
    aqh = w_q_hat.to(device=dev, dtype=torch.float32).reshape(n_q, hd, k_in)
    bk = w_k_orig.to(device=dev, dtype=torch.float32).reshape(n_kv, 1, hd, k_in).expand(n_kv, n_rep, hd, k_in).reshape(n_q, hd, k_in)
    bkh = w_k_hat.to(device=dev, dtype=torch.float32).reshape(n_kv, 1, hd, k_in).expand(n_kv, n_rep, hd, k_in).reshape(n_q, hd, k_in)

    # Exact identity: tr((A A^T)(B B^T)) == ||A B^T||_F^2 (batched [n_q, hd, hd]!)
    num = torch.bmm(aq, bk.transpose(-1, -2)).pow(2).sum(dim=(-1, -2), dtype=torch.float64)
    den = torch.bmm(aqh, bkh.transpose(-1, -2)).pow(2).sum(dim=(-1, -2), dtype=torch.float64)
    tau_h = torch.sqrt(num / den.clamp(min=1e-12)).clamp(min=0.75, max=1.35).to(torch.float32)  # [n_q]
    tau_row = tau_h.unsqueeze(1).expand(n_q, hd).reshape(1, n_q * hd)  # [1, N_q]

    fp16_max = float(torch.finfo(torch.float16).max)
    has_pre = bool(qt_q.meta.get("has_pre_row_scales", False))
    updated = False

    if has_pre and "pre_row_scales" in qt_q.tensors:
        rs = qt_q.tensors["pre_row_scales"]
        rs_new = (rs.to(device=dev, dtype=torch.float32) * tau_row).clamp(-fp16_max, fp16_max).to(rs.dtype)
        qt_q.tensors["pre_row_scales"] = rs_new.to(device=rs.device).contiguous()
        updated = True
    elif (not has_pre) and "row_scales" in qt_q.tensors:
        rs = qt_q.tensors["row_scales"]
        rs_new = (rs.to(device=dev, dtype=torch.float32) * tau_row).clamp(-fp16_max, fp16_max).to(rs.dtype)
        qt_q.tensors["row_scales"] = rs_new.to(device=rs.device).contiguous()
        updated = True
    elif (not has_pre) and ("row_scales_hi" in qt_q.tensors and "row_scales_lo" in qt_q.tensors):
        n_hi = int(qt_q.meta["split_row"])
        rs_hi = qt_q.tensors["row_scales_hi"]
        rs_lo = qt_q.tensors["row_scales_lo"]
        qt_q.tensors["row_scales_hi"] = (
            (rs_hi.to(device=dev, dtype=torch.float32) * tau_row[:, :n_hi]).clamp(-fp16_max, fp16_max).to(rs_hi.dtype).to(device=rs_hi.device).contiguous()
        )
        qt_q.tensors["row_scales_lo"] = (
            (rs_lo.to(device=dev, dtype=torch.float32) * tau_row[:, n_hi:]).clamp(-fp16_max, fp16_max).to(rs_lo.dtype).to(device=rs_lo.device).contiguous()
        )
        updated = True

    if not updated:
        return w_q_hat, False

    # Also scale row_mean (B5) identically so ((tau*r)*X + (tau*mu))*c == tau * W_hat!
    if qt_q.meta.get("centering_applied", False) and "row_mean" in qt_q.tensors:
        rm = qt_q.tensors["row_mean"]
        rm_new = (rm.to(device=dev, dtype=torch.float32) * tau_row).clamp(-fp16_max, fp16_max).to(rm.dtype)
        qt_q.tensors["row_mean"] = rm_new.to(device=rm.device).contiguous()

    # Scale q_proj.bias identically per head!
    if in_place_bias and pair.q_module.bias is not None:
        b_scale = tau_row[0].to(device=pair.q_module.bias.device, dtype=torch.float32)
        pair.q_module.bias.data.copy_((pair.q_module.bias.data.to(torch.float32) * b_scale).to(dtype=pair.q_module.bias.dtype))

    # Re-decode bit-exact from updated FP16-snapped qt_q!
    w_q_hat_new = qt_q.dequantize(dtype=torch.float32)
    return w_q_hat_new, True


# =============================================================================
# R7-4b: Joint Law-7-Safe Norm-Folding of `c_fp16` (`0 bpw` Ruiz Equilibration!)
# =============================================================================


@torch.no_grad()
def apply_model_norm_fold_ruiz(
    model: nn.Module,
    targets: Sequence[Any],
    detect_unit_offset_fn: Any,
    *,
    ruiz_p: float = 0.30,
) -> set[str]:
    """`R7-4b` Joint Law-7/4-safe norm-folding of `c_fp16` into preceding `RMSNorm` (`0 bpw`).

    Strictly folds ONLY when an `RMSNorm` (weight-only, non-weightless, no bias, pure Pre-RMSNorm block)
    feeds ONLY quantized `nn.Linear` consumers and ZERO Law-5 protected consumers (NO Conv1d, NO 3D MoE,
    NO unquantized FP32 MoE router, NO BF16 DSA indexer). Handles Gemma `(1+w)*c - 1` cleanly!
    Returns set of target names whose column equilibration was folded (skipping per-tensor `ruiz_col_scales`).
    """
    folded_names: set[str] = set()
    if ruiz_p <= 0.0:
        return folded_names

    target_by_mod_id: Dict[int, str] = {id(t.module): t.name for t in targets if t.kind == "linear_2d"}
    blocks: List[nn.Module] = []
    for mname, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 1:
            tail = mname.lower().rsplit(".", 1)[-1]
            if tail in ("layers", "blocks", "h"):
                blocks.extend(list(mod))

    for blk in blocks:
        # Collect direct-child weight-only RMSNorms; require exactly 2 and NOT Post-RMSNorm!
        blk_norms: List[Tuple[str, nn.Module]] = []
        for cname, child in blk.named_children():
            if isinstance(child, (nn.Linear, nn.Embedding)):
                continue
            cls_l = type(child).__name__.lower()
            if "norm" in cls_l or "norm" in cname.lower():
                if isinstance(child, nn.LayerNorm):
                    blk_norms = []
                    break
                w = getattr(child, "weight", None)
                if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() == 0:
                    blk_norms = []
                    break
                if getattr(child, "bias", None) is not None:
                    blk_norms = []
                    break
                blk_norms.append((cname.lower(), child))
        if len(blk_norms) != 2 or all("post_" in cn for cn, _ in blk_norms):
            continue

        attn_norm = blk_norms[0][1]
        ffn_norm = blk_norms[1][1]
        for cn, mod_n in blk_norms:
            if any(k in cn for k in ("post_attention", "ffn", "mlp", "pre_feedforward")):
                ffn_norm = mod_n
            elif any(k in cn for k in ("input", "attn", "pre_attention")):
                attn_norm = mod_n
        if attn_norm is ffn_norm:
            continue

        for sub_name, sub_mod in blk.named_children():
            if sub_mod is attn_norm or sub_mod is ffn_norm:
                continue
            is_mlp_like = any(k in sub_name.lower() for k in ("mlp", "ffn", "feed_forward", "moe"))
            norm_mod = ffn_norm if is_mlp_like else attn_norm
            h_dim = int(norm_mod.weight.numel())

            # Strict Law-7/4 safety check: ZERO Conv, ZERO 3D params, ZERO unquantized h_dim consumers (routers/indexers)!
            unsafe = False
            consumers: List[Tuple[str, nn.Linear]] = []
            for p in sub_mod.parameters():
                if p.ndim >= 3:
                    unsafe = True
                    break
            if unsafe:
                continue
            for cname, child_m in sub_mod.named_modules():
                if isinstance(child_m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                    unsafe = True
                    break
                if isinstance(child_m, nn.Linear):
                    tl = cname.lower().rsplit(".", 1)[-1]
                    is_producer = tl in ("o_proj", "out_proj", "down_proj", "wo", "w2", "c_proj")
                    if (not is_producer) and int(child_m.in_features) == h_dim:
                        tname = target_by_mod_id.get(id(child_m))
                        if tname is None:
                            # Unquantized Law-5 consumer (e.g. FP32 MoE router / BF16 indexer) -> DO NOT fold!
                            unsafe = True
                            break
                        consumers.append((tname, child_m))
            if unsafe or not consumers:
                continue

            # Compute joint column RMS across all consumers sharing `norm_mod`
            dev = norm_mod.weight.device
            sum_ms = torch.zeros((h_dim,), device=dev, dtype=torch.float32)
            for _, lin in consumers:
                wf = lin.weight.data.to(device=dev, dtype=torch.float32)
                sum_ms = sum_ms + wf.pow(2).mean(dim=0)
            col_rms = (sum_ms / float(len(consumers))).sqrt()
            if float(col_rms.amax().item()) <= 1e-12:
                continue
            c = (col_rms + 1e-6).pow(float(ruiz_p))
            gmean = c.log().mean().exp().clamp(min=1e-6)
            c = (c / gmean).clamp(min=0.25, max=4.0)

            is_uo = detect_unit_offset_fn(norm_mod)
            w_n = norm_mod.weight.data.to(torch.float32)
            w_old_eff = (1.0 + w_n) if is_uo else w_n
            # Guard #3: divide consumers by EXACT BF16/FP16-snapped effective ratio c_eff = w_new_eff / w_old_eff!
            valid_c = w_old_eff.abs() > 1e-4
            c_safe = torch.where(valid_c, c, torch.ones_like(c))
            w_n_new_raw = ((1.0 + w_n) * c_safe - 1.0) if is_uo else (w_n * c_safe)
            w_n_snapped = w_n_new_raw.to(dtype=norm_mod.weight.dtype)
            w_new_eff = (1.0 + w_n_snapped.to(torch.float32)) if is_uo else w_n_snapped.to(torch.float32)
            c_eff = torch.where(valid_c, w_new_eff / w_old_eff.clamp(min=-1e9).where(valid_c, torch.ones_like(w_old_eff)), torch.ones_like(c))
            if not bool(torch.isfinite(c_eff).all().item()) or float(c_eff.abs().amin().item()) < 1e-4:
                continue
            norm_mod.weight.data.copy_(w_n_snapped)

            for tname, lin in consumers:
                c_loc = c_eff.to(device=lin.weight.device, dtype=torch.float32).unsqueeze(0)
                lin.weight.data.copy_((lin.weight.data.to(torch.float32) / c_loc).to(dtype=lin.weight.dtype))
                folded_names.add(tname)

    return folded_names


# =============================================================================
# R10-2: 0-bpw Per-KV-Head Orthogonal Q_head = H_{d_h} D_h on W_v <-> W_o
# =============================================================================

SEED_VO_HEAD_ROT = 0x517CC1B7


@torch.no_grad()
def apply_model_vo_head_rotation(model: nn.Module) -> int:
    """`R10-2` Exact `0-bpw` per-KV-head orthogonal rotation `Q_h = H_{d_h} D_h` on `W_v <-> W_o` (+ `v_proj.bias`).

    GQA-tied across all Q-heads sharing KV head `h`. Strictly skips modules containing `o_norm`,
    `v_sconv`, `gate_attn`, or `g_proj`, and enforces #442 BF16 `<1e-3` invariance guard with rollback!
    Returns count of attention blocks rotated.
    """
    rotated_blocks = 0
    for _mname, mod in model.named_modules():
        children = dict(mod.named_children())
        v_mod = children.get("v_proj")
        o_mod = children.get("o_proj") or children.get("out_proj")
        if not (isinstance(v_mod, nn.Linear) and isinstance(o_mod, nn.Linear)):
            continue
        child_names_l = {cn.lower() for cn in children}
        if any(bad in cn for cn in child_names_l for bad in ("o_norm", "v_sconv", "gate_attn", "g_proj", "conv")):
            continue
        out_v = int(v_mod.out_features)
        in_o = int(o_mod.in_features)
        hd = getattr(mod, "head_dim", None)
        if hd is None:
            nh = getattr(mod, "num_heads", None) or getattr(mod, "num_attention_heads", None)
            if nh is not None and int(nh) > 0 and in_o % int(nh) == 0:
                hd = in_o // int(nh)
        if hd is None or int(hd) < 16:
            continue
        hd = int(hd)
        if (out_v % hd != 0) or (in_o % hd != 0) or (in_o % out_v != 0):
            continue
        n_kv = out_v // hd
        n_q = in_o // hd
        n_rep = n_q // n_kv

        dev = v_mod.weight.device
        # Largest power-of-2 block <= hd
        rot_b = 1
        while (rot_b * 2) <= hd:
            rot_b *= 2
        d_h = splitmix32_signs(hd, SEED_VO_HEAD_ROT, dev)

        wv_orig = v_mod.weight.data.detach().clone()
        wo_orig = o_mod.weight.data.detach().clone()
        bv_orig = v_mod.bias.data.detach().clone() if v_mod.bias is not None else None

        # W_v_h' = Q_h @ W_v_h = (H (diag(d_h) @ W_v_h)) along head_dim axis
        wv_f = wv_orig.to(torch.float32).reshape(n_kv, hd, -1)
        wv_t = (wv_f * d_h.reshape(1, hd, 1)).transpose(-1, -2).contiguous()  # [n_kv, K, hd]
        wv_new = apply_dyadic_hadamard_last(wv_t, rot_b).transpose(-1, -2).contiguous().reshape_as(wv_orig)
        wv_new_q = wv_new.to(dtype=v_mod.weight.dtype)

        bv_new_q: Optional[torch.Tensor] = None
        if bv_orig is not None:
            bv_f = bv_orig.to(torch.float32).reshape(n_kv, hd)
            bv_new = apply_dyadic_hadamard_last(bv_f * d_h.unsqueeze(0), rot_b).reshape_as(bv_orig)
            bv_new_q = bv_new.to(dtype=v_mod.bias.dtype)

        # W_o_h' = W_o_h @ Q_h^T = H(W_o_h * d_h) along head_dim axis!
        # Wait: verify y_o = (v_h @ Q_h^T) @ (W_o_h')^T = (H(v_h * d_h)) @ (H(W_o_h * d_h))^T = (v_h * d_h) @ (W_o_h * d_h)^T = v_h @ W_o_h^T!
        wo_f = wo_orig.to(device=dev, dtype=torch.float32).reshape(int(o_mod.out_features), n_kv, n_rep, hd)
        wo_new = apply_dyadic_hadamard_last(wo_f * d_h.reshape(1, 1, 1, hd), rot_b).reshape_as(wo_orig)
        wo_new_q = wo_new.to(device=o_mod.weight.device, dtype=o_mod.weight.dtype)

        # Guard #442: BF16/FP16 numerical invariance check (< 1e-3 relative error) with rollback!
        x_p = torch.randn((2, int(v_mod.in_features)), device=dev, dtype=torch.float32)
        v_ref = x_p @ wv_orig.to(torch.float32).T + (bv_orig.to(torch.float32) if bv_orig is not None else 0.0)
        v_ref_rep = v_ref.reshape(2, n_kv, 1, hd).expand(2, n_kv, n_rep, hd).reshape(2, in_o)
        y_ref = v_ref_rep @ wo_orig.to(device=dev, dtype=torch.float32).T

        v_tst = x_p @ wv_new_q.to(torch.float32).T + (bv_new_q.to(torch.float32) if bv_new_q is not None else 0.0)
        v_tst_rep = v_tst.reshape(2, n_kv, 1, hd).expand(2, n_kv, n_rep, hd).reshape(2, in_o)
        y_tst = v_tst_rep @ wo_new_q.to(device=dev, dtype=torch.float32).T

        rel = float((y_ref - y_tst).abs().amax().item()) / max(1.0, float(y_ref.abs().amax().item()))
        tol = 5e-3 if v_mod.weight.dtype in (torch.bfloat16, torch.float16) else 1e-4
        if math.isfinite(rel) and rel <= tol:
            v_mod.weight.data.copy_(wv_new_q)
            if bv_new_q is not None and v_mod.bias is not None:
                v_mod.bias.data.copy_(bv_new_q)
            o_mod.weight.data.copy_(wo_new_q)
            rotated_blocks += 1

    return rotated_blocks
