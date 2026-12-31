"""Frank Optional kaiPTQ-Style Low-Rank Nonlinear BF16 Residual MoE Compensator.

Adds a tiny low-rank nonlinear BF16 residual MLP branch:
    y += B @ silu(A @ x^T)^T   (A: [rank, in_features], B: [out_features, rank])
completely orthogonal to stock Mode-N / Mode-M / Mode-C MMA weight layouts
(~0.005-0.02 bpw on MoE models, 0 host syncs, 100% CUDA-graph capture safe).
"""
from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .container import DEFAULT_ALIGNMENT, FRK1BlobSpec, FRK1TensorRecord
from .laws import FrankMode, assert_finite_weight


class FrankNonlinearCompensator(nn.Module):
    """Low-rank nonlinear BF16 residual compensator `y += (F.silu(x @ A.T) @ B.T) * scale`.

    100% CUDA-graph capture safe (zero host syncs, zero dynamic control flow) and
    serializable directly into FRK1 containers (`storage="nonlinear_compensator"`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        scale: float = 1.0,
        a_weight: torch.Tensor | None = None,
        b_weight: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0 or rank <= 0:
            raise ValueError(
                f"in_features, out_features, rank must be positive, got ({in_features}, {out_features}, {rank})"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scale = float(scale)

        if a_weight is None:
            a_t = torch.zeros((self.rank, self.in_features), dtype=dtype)
        else:
            assert_finite_weight(a_weight, "a_weight")
            if tuple(a_weight.shape) != (self.rank, self.in_features):
                raise ValueError(f"a_weight shape {tuple(a_weight.shape)} != ({self.rank}, {self.in_features})")
            a_t = a_weight.detach().to(dtype=dtype).contiguous()

        if b_weight is None:
            b_t = torch.zeros((self.out_features, self.rank), dtype=dtype)
        else:
            assert_finite_weight(b_weight, "b_weight")
            if tuple(b_weight.shape) != (self.out_features, self.rank):
                raise ValueError(f"b_weight shape {tuple(b_weight.shape)} != ({self.out_features}, {self.rank})")
            b_t = b_weight.detach().to(dtype=dtype).contiguous()

        self.register_buffer("a_weight", a_t)
        self.register_buffer("b_weight", b_t)

    def counted_bytes(self) -> int:
        return int(
            self.a_weight.numel() * self.a_weight.element_size()
            + self.b_weight.numel() * self.b_weight.element_size()
        )

    def effective_bpw(self, base_params: int) -> float:
        return 8.0 * self.counted_bytes() / float(max(1, int(base_params)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a_weight
        x_in = x if x.dtype == a.dtype else x.to(a.dtype)
        h = F.silu(F.linear(x_in, a))
        out = F.linear(h, self.b_weight)
        if self.scale != 1.0:
            out = out * self.scale
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def to_frk1_record(self, name: str) -> FRK1TensorRecord:
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.FP8_BLK128,
            logical_shape=(self.out_features, self.in_features),
            blobs=[
                FRK1BlobSpec("a_weight", self.a_weight.detach().cpu().contiguous(), "weight", DEFAULT_ALIGNMENT),
                FRK1BlobSpec("b_weight", self.b_weight.detach().cpu().contiguous(), "weight", DEFAULT_ALIGNMENT),
            ],
            fusion_group=0,
            rot_seed=0,
            s_global=float(self.scale),
            group_size=16,
            superblock_size=32,
            extra_meta={
                "storage": "nonlinear_compensator",
                "role": "kaiptq_moe_compensator",
                "rank": int(self.rank),
                "in_features": int(self.in_features),
                "out_features": int(self.out_features),
                "scale": float(self.scale),
            },
        )

    @classmethod
    def from_frk1_record(cls, rec: FRK1TensorRecord) -> "FrankNonlinearCompensator":
        bmap = {b.name: b.tensor for b in rec.blobs}
        a_w = bmap["a_weight"]
        b_w = bmap["b_weight"]
        rank = int(rec.extra_meta.get("rank", a_w.shape[0]))
        in_f = int(rec.extra_meta.get("in_features", a_w.shape[1]))
        out_f = int(rec.extra_meta.get("out_features", b_w.shape[0]))
        scale = float(rec.extra_meta.get("scale", rec.s_global))
        return cls(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            scale=scale,
            a_weight=a_w,
            b_weight=b_w,
            dtype=a_w.dtype,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, scale={self.scale}, bytes={self.counted_bytes()}"
        )


def fit_moe_compensator(
    h_in: torch.Tensor,
    residual_out: torch.Tensor,
    *,
    rank: int = 64,
    steps: int = 120,
    lr: float = 2e-2,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[FrankNonlinearCompensator, Dict[str, float]]:
    """Offline fit of low-rank nonlinear compensator `B @ silu(A @ H^T)` to `residual_out = Y_ref - Y_quant`."""
    assert_finite_weight(h_in, "h_in")
    assert_finite_weight(residual_out, "residual_out")
    if h_in.ndim != 2 or residual_out.ndim != 2 or h_in.shape[0] != residual_out.shape[0]:
        raise ValueError(
            f"Expected h_in [T, K] and residual_out [T, N] with same T, got {tuple(h_in.shape)} and {tuple(residual_out.shape)}"
        )

    t_len, in_f = h_in.shape
    out_f = residual_out.shape[1]
    eff_rank = max(1, min(int(rank), in_f, out_f, t_len))
    dev = h_in.device

    x32 = h_in.detach().to(device=dev, dtype=torch.float32)
    r32 = residual_out.detach().to(device=dev, dtype=torch.float32)
    init_mse = float(r32.pow(2).mean().item())

    if init_mse == 0.0:
        comp = FrankNonlinearCompensator(in_f, out_f, rank=eff_rank, dtype=dtype).to(dev)
        return comp, {"initial_mse": 0.0, "final_mse": 0.0, "rel_reduction": 0.0}

    # SVD-seeded initialization of A from top input covariance directions, closed-form ridge init for B
    with torch.no_grad():
        _, _, vh = torch.linalg.svd(x32, full_matrices=False)
        a_init = vh[:eff_rank].clone()  # [rank, in_f]
        if a_init.shape[0] < eff_rank:
            pad = torch.randn((eff_rank - a_init.shape[0], in_f), device=dev, dtype=torch.float32) * 0.02
            a_init = torch.cat([a_init, pad], dim=0)
        z0 = F.silu(x32 @ a_init.T)  # [T, rank]
        gram = z0.T @ z0 + 1e-4 * torch.eye(eff_rank, device=dev, dtype=torch.float32)
        b_init = torch.linalg.solve(gram, z0.T @ r32).T.contiguous()  # [out_f, rank]

    a_param = nn.Parameter(a_init.clone())
    b_param = nn.Parameter(b_init.clone())
    opt = torch.optim.Adam([a_param, b_param], lr=float(lr))

    best_mse = float((r32 - F.silu(x32 @ a_param.T) @ b_param.T).pow(2).mean().item())
    best_a = a_param.detach().clone()
    best_b = b_param.detach().clone()

    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        pred = F.linear(F.silu(F.linear(x32, a_param)), b_param)
        loss = (pred - r32).pow(2).mean()
        loss.backward()
        opt.step()
        lv = float(loss.item())
        if lv < best_mse:
            best_mse = lv
            best_a = a_param.detach().clone()
            best_b = b_param.detach().clone()

    comp = FrankNonlinearCompensator(
        in_features=in_f,
        out_features=out_f,
        rank=eff_rank,
        scale=1.0,
        a_weight=best_a.to(dtype=dtype),
        b_weight=best_b.to(dtype=dtype),
        dtype=dtype,
    ).to(dev)

    with torch.no_grad():
        pred_bf = comp(x32.to(dtype=dtype)).to(torch.float32)
        final_mse = float((r32 - pred_bf).pow(2).mean().item())
    # Monotonic guard: if BF16 rounding failed to beat zero compensator, zero out B
    if final_mse > init_mse:
        comp.b_weight.zero_()
        final_mse = init_mse

    rel_red = (init_mse - final_mse) / max(init_mse, 1e-12)
    return comp, {
        "initial_mse": init_mse,
        "final_mse": final_mse,
        "rel_reduction": rel_red,
    }


class FrankLinearCompensator(nn.Module):
    """Closed-form X-weighted low-rank BF16 linear residual compensator `y += (x @ A.T) @ B.T`.

    100% CUDA-graph capture safe (2 tiny BF16 cuBLAS GEMMs, ~10-15 us, 0 host syncs),
    orthogonal to Marlin PTX / Blackwell Tensor Core MMA layouts, and serializable into
    FRK1 containers (`storage="linear_compensator"`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        scale: float = 1.0,
        a_weight: torch.Tensor | None = None,
        b_weight: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0 or rank <= 0:
            raise ValueError(
                f"in_features, out_features, rank must be positive, got ({in_features}, {out_features}, {rank})"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scale = float(scale)

        if a_weight is None:
            a_t = torch.zeros((self.rank, self.in_features), dtype=dtype)
        else:
            assert_finite_weight(a_weight, "a_weight")
            if tuple(a_weight.shape) != (self.rank, self.in_features):
                raise ValueError(f"a_weight shape {tuple(a_weight.shape)} != ({self.rank}, {self.in_features})")
            a_t = a_weight.detach().to(dtype=dtype).contiguous()

        if b_weight is None:
            b_t = torch.zeros((self.out_features, self.rank), dtype=dtype)
        else:
            assert_finite_weight(b_weight, "b_weight")
            if tuple(b_weight.shape) != (self.out_features, self.rank):
                raise ValueError(f"b_weight shape {tuple(b_weight.shape)} != ({self.out_features}, {self.rank})")
            b_t = b_weight.detach().to(dtype=dtype).contiguous()

        self.register_buffer("a_weight", a_t)
        self.register_buffer("b_weight", b_t)

    def counted_bytes(self) -> int:
        return int(
            self.a_weight.numel() * self.a_weight.element_size()
            + self.b_weight.numel() * self.b_weight.element_size()
        )

    def effective_bpw(self, base_params: int) -> float:
        return 8.0 * self.counted_bytes() / float(max(1, int(base_params)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a_weight
        x_in = x if x.dtype == a.dtype else x.to(a.dtype)
        h = F.linear(x_in, a)
        out = F.linear(h, self.b_weight)
        if self.scale != 1.0:
            out = out * self.scale
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def to_frk1_record(self, name: str) -> FRK1TensorRecord:
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.FP8_BLK128,
            logical_shape=(self.out_features, self.in_features),
            blobs=[
                FRK1BlobSpec("a_weight", self.a_weight.detach().cpu().contiguous(), "weight", DEFAULT_ALIGNMENT),
                FRK1BlobSpec("b_weight", self.b_weight.detach().cpu().contiguous(), "weight", DEFAULT_ALIGNMENT),
            ],
            fusion_group=0,
            rot_seed=0,
            s_global=float(self.scale),
            group_size=16,
            superblock_size=32,
            extra_meta={
                "storage": "linear_compensator",
                "role": "svdq_linear_compensator",
                "rank": int(self.rank),
                "in_features": int(self.in_features),
                "out_features": int(self.out_features),
                "scale": float(self.scale),
            },
        )

    @classmethod
    def from_frk1_record(cls, rec: FRK1TensorRecord) -> "FrankLinearCompensator":
        bmap = {b.name: b.tensor for b in rec.blobs}
        a_w = bmap["a_weight"]
        b_w = bmap["b_weight"]
        rank = int(rec.extra_meta.get("rank", a_w.shape[0]))
        in_f = int(rec.extra_meta.get("in_features", a_w.shape[1]))
        out_f = int(rec.extra_meta.get("out_features", b_w.shape[0]))
        scale = float(rec.extra_meta.get("scale", rec.s_global))
        return cls(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            scale=scale,
            a_weight=a_w,
            b_weight=b_w,
            dtype=a_w.dtype,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, scale={self.scale}, bytes={self.counted_bytes()}"
        )


@torch.no_grad()
def fit_linear_svd_compensator(
    w_ref: torch.Tensor,
    w_quant_deq: torch.Tensor,
    x_cal: torch.Tensor | None = None,
    *,
    rank: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    s_floor_ratio: float = 0.25,
    niter: int = 2,
) -> Tuple[FrankLinearCompensator | None, Dict[str, float]]:
    """Closed-form activation-weighted low-rank SVD residual compensator (`W - W_q ≈ B @ A`).

    Uses fast randomized `torch.svd_lowrank` on `(W_ref - W_quant) * diag(s_k)` where `s_k`
    is the clamped per-channel RMS of `x_cal` (floor `s_floor_ratio * median(x_rms)` prevents
    inverse-scale blowup on unactivated calibration channels). Enforces strict Law-3 monotonic
    improvement on both calibration output MSE and unweighted weight Frobenius error.
    """
    assert_finite_weight(w_ref, "w_ref")
    assert_finite_weight(w_quant_deq, "w_quant_deq")
    if w_ref.ndim != 2 or w_quant_deq.shape != w_ref.shape:
        raise ValueError(f"Expected matching 2D weights, got {tuple(w_ref.shape)} vs {tuple(w_quant_deq.shape)}")
    out_f, in_f = int(w_ref.shape[0]), int(w_ref.shape[1])
    eff_rank = max(0, min(int(rank), out_f - 1, in_f - 1))
    if eff_rank <= 0:
        return None, {"initial_mse": 0.0, "final_mse": 0.0, "rel_reduction": 0.0, "accepted": 0.0}

    dev = w_ref.device
    err = (w_ref.detach().to(device=dev, dtype=torch.float32) - w_quant_deq.detach().to(device=dev, dtype=torch.float32))
    w_err_before = float(err.pow(2).mean().item())
    if w_err_before <= 1e-18:
        return None, {"initial_mse": 0.0, "final_mse": 0.0, "rel_reduction": 0.0, "accepted": 0.0}

    x32 = x_cal.detach().to(device=dev, dtype=torch.float32) if (x_cal is not None and x_cal.numel() > 0) else None
    if x32 is not None and x32.ndim == 2 and x32.shape[1] == in_f:
        x_rms = x32.pow(2).mean(dim=0).sqrt()
        med = float(x_rms.median().item())
        s_floor = max(1e-4, float(s_floor_ratio) * max(med, 1e-4))
        s_k = x_rms.clamp(min=s_floor)
        # Cap extreme ratio so one calibration spike cannot destroy all other channels
        s_k = s_k.clamp(max=s_floor * 64.0)
        ew = err * s_k.unsqueeze(0)
        y_err_before = float(torch.matmul(x32, err.T).pow(2).mean().item())
    else:
        s_k = None
        ew = err
        y_err_before = w_err_before

    q_oversamp = min(eff_rank + 8, min(out_f, in_f))
    u, s_vals, v = torch.svd_lowrank(ew, q=q_oversamp, niter=max(2, int(niter)))
    u_r = u[:, :eff_rank]
    s_r = s_vals[:eff_rank]
    v_r = v[:, :eff_rank]  # [in_f, eff_rank]

    # Split singular values symmetrically (sqrt(S)) across A and B for optimal BF16 dynamic range
    s_sqrt = s_r.clamp(min=0.0).sqrt()
    if s_k is not None:
        a_f32 = (v_r * s_sqrt.unsqueeze(0)).T / s_k.unsqueeze(0)  # [r, in_f]
    else:
        a_f32 = (v_r * s_sqrt.unsqueeze(0)).T
    b_f32 = u_r * s_sqrt.unsqueeze(0)  # [out_f, r]

    a_bf = a_f32.to(dtype=dtype).contiguous()
    b_bf = b_f32.to(dtype=dtype).contiguous()
    if not (torch.isfinite(a_bf).all() and torch.isfinite(b_bf).all()):
        return None, {"initial_mse": y_err_before, "final_mse": y_err_before, "rel_reduction": 0.0, "accepted": 0.0}

    # Strict Law-3 monotonic guard on BOTH calibration output MSE and unweighted weight norm
    ba_f32 = torch.matmul(b_bf.to(torch.float32), a_bf.to(torch.float32))
    w_err_after = float((err - ba_f32).pow(2).mean().item())
    if x32 is not None and x32.ndim == 2 and x32.shape[1] == in_f:
        y_res = torch.matmul(x32, err.T) - torch.matmul(torch.matmul(x32, a_bf.to(torch.float32).T), b_bf.to(torch.float32).T)
        y_err_after = float(y_res.pow(2).mean().item())
    else:
        y_err_after = w_err_after

    # Reject if it doesn't meaningfully reduce output MSE (>= 3%) or harms unweighted weight Frobenius by > 5%
    if y_err_after >= 0.97 * y_err_before or w_err_after > 1.05 * w_err_before:
        return None, {
            "initial_mse": y_err_before,
            "final_mse": y_err_before,
            "rel_reduction": 0.0,
            "accepted": 0.0,
        }

    comp = FrankLinearCompensator(
        in_features=in_f,
        out_features=out_f,
        rank=eff_rank,
        scale=1.0,
        a_weight=a_bf.cpu(),
        b_weight=b_bf.cpu(),
        dtype=dtype,
    )
    rel_red = (y_err_before - y_err_after) / max(y_err_before, 1e-12)
    return comp, {
        "initial_mse": y_err_before,
        "final_mse": y_err_after,
        "rel_reduction": rel_red,
        "accepted": 1.0,
    }


class FrankMoEOuterCompensator(nn.Module):
    """Per-expert BF16 low-rank outer residual compensator for 3D packed MoE layers (`E` experts).

    Applies `out += sum_k topk_weights[:, k] * (B[e_k] @ (A[e_k] @ x))` using ONLY the
    `M * top_k` active `(token, expert)` pairs (`a_weight: [E, r, H]`, `b_weight: [E, H, r]`).
    Zero dynamic tensor shapes -> 100% CUDA-graph capture & replay safe, compatible with
    Marlin NVFP4 MoE, Marlin FP8 MoE, and GPU-resident Mode-C MoE.
    """

    def __init__(self, a_weight: torch.Tensor, b_weight: torch.Tensor) -> None:
        super().__init__()
        assert_finite_weight(a_weight, "moe_comp.a_weight")
        assert_finite_weight(b_weight, "moe_comp.b_weight")
        if a_weight.ndim != 3 or b_weight.ndim != 3:
            raise ValueError(f"Expected 3D [E, r, H] and [E, H, r], got {tuple(a_weight.shape)}, {tuple(b_weight.shape)}")
        if a_weight.shape[0] != b_weight.shape[0] or a_weight.shape[1] != b_weight.shape[2] or a_weight.shape[2] != b_weight.shape[1]:
            raise ValueError(f"Shape mismatch: a={tuple(a_weight.shape)} vs b={tuple(b_weight.shape)}")
        self.num_experts = int(a_weight.shape[0])
        self.rank = int(a_weight.shape[1])
        self.hidden_size = int(a_weight.shape[2])
        self.register_buffer("a_weight", a_weight.detach().contiguous())
        self.register_buffer("b_weight", b_weight.detach().contiguous())

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        m_tok, h_dim = int(x.shape[0]), int(x.shape[1])
        top_k = int(topk_ids.shape[1])
        dt = self.a_weight.dtype
        flat_ids = topk_ids.reshape(-1).to(dtype=torch.long)
        x_rep = x.to(dt).repeat_interleave(top_k, dim=0).unsqueeze(1)
        a_sel = self.a_weight.index_select(0, flat_ids)
        b_sel = self.b_weight.index_select(0, flat_ids)
        mid = torch.bmm(x_rep, a_sel.transpose(1, 2))
        res = torch.bmm(mid, b_sel.transpose(1, 2)).squeeze(1)
        res = (res.view(m_tok, top_k, h_dim) * topk_weights.to(dt).unsqueeze(-1)).sum(dim=1)
        return res.to(x.dtype)

    def to_frk1_record(self, name: str) -> FRK1TensorRecord:
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.FP8_BLK128,
            logical_shape=(self.num_experts * self.hidden_size, self.hidden_size),
            blobs=[
                FRK1BlobSpec("a_weight", self.a_weight.detach().contiguous(), "meta", 128),
                FRK1BlobSpec("b_weight", self.b_weight.detach().contiguous(), "meta", 128),
            ],
            fusion_group=0,
            rot_seed=0,
            s_global=1.0,
            group_size=self.rank,
            superblock_size=1,
            extra_meta={
                "storage": "moe_outer_compensator",
                "num_experts": self.num_experts,
                "rank": self.rank,
                "hidden_size": self.hidden_size,
            },
        )

    @classmethod
    def from_frk1_record(cls, rec: FRK1TensorRecord) -> "FrankMoEOuterCompensator":
        bmap = {b.name: b.tensor for b in rec.blobs}
        return cls(a_weight=bmap["a_weight"], b_weight=bmap["b_weight"])


def fit_moe_outer_svd_compensator(
    w13_ref: torch.Tensor,
    w2_ref: torch.Tensor,
    w13_quant_deq: torch.Tensor,
    w2_quant_deq: torch.Tensor,
    x_cal: torch.Tensor,
    *,
    rank: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    ridge_rel: float = 1e-2,
) -> Tuple[FrankMoEOuterCompensator | None, Dict[str, float]]:
    """Fit ridge-regularized per-expert outer BF16 low-rank residual compensators (`E, r, H`).

    For each expert `e`, computes exact SwiGLU quantization error `dY = f_e(X) - f_{e,q}(X)` on
    `x_cal`, solves `R_e = argmin ||dY - X R_e^T||_F^2 + lambda ||R_e||_F^2`, truncates `R_e` to
    rank `r` via SVD, and enforces strict Law-3 per-expert MSE reduction (>= 3%, else zeroes that expert).
    """
    e_cnt = int(w13_ref.shape[0])
    h_dim = int(w13_ref.shape[2])
    eff_r = max(1, min(int(rank), h_dim - 1))
    dev = w13_ref.device
    x32 = x_cal.detach().to(device=dev, dtype=torch.float32)
    if x32.ndim != 2 or x32.shape[1] != h_dim or x32.shape[0] < 4:
        return None, {"accepted_experts": 0.0, "total_experts": float(e_cnt), "rel_reduction": 0.0}

    gram = x32.T @ x32
    lam = max(1e-5, float(ridge_rel) * float(gram.diagonal().mean().item()))
    gram_reg = gram + lam * torch.eye(h_dim, device=dev, dtype=torch.float32)
    try:
        chol = torch.linalg.cholesky(gram_reg)
    except RuntimeError:
        return None, {"accepted_experts": 0.0, "total_experts": float(e_cnt), "rel_reduction": 0.0}

    a_all = torch.zeros((e_cnt, eff_r, h_dim), device=dev, dtype=dtype)
    b_all = torch.zeros((e_cnt, h_dim, eff_r), device=dev, dtype=dtype)
    tot_before = 0.0
    tot_after = 0.0
    accepted = 0

    for e in range(e_cnt):
        w13_r = w13_ref[e].to(device=dev, dtype=torch.float32)
        w2_r = w2_ref[e].to(device=dev, dtype=torch.float32)
        w13_q = w13_quant_deq[e].to(device=dev, dtype=torch.float32)
        w2_q = w2_quant_deq[e].to(device=dev, dtype=torch.float32)

        g_r, u_r = F.linear(x32, w13_r).chunk(2, dim=-1)
        y_r = F.linear(F.silu(g_r) * u_r, w2_r)
        g_q, u_q = F.linear(x32, w13_q).chunk(2, dim=-1)
        y_q = F.linear(F.silu(g_q) * u_q, w2_q)

        dy = y_r - y_q
        mse_b = float(dy.pow(2).mean().item())
        tot_before += mse_b
        if mse_b <= 1e-16:
            tot_after += mse_b
            continue

        rhs = x32.T @ dy
        r_t = torch.cholesky_solve(rhs, chol)
        u, s, v = torch.svd_lowrank(r_t.T, q=min(eff_r + 4, h_dim), niter=2)
        s_sq = s[:eff_r].clamp(min=0.0).sqrt()
        a_e = (v[:, :eff_r] * s_sq.unsqueeze(0)).T.to(dtype)
        b_e = (u[:, :eff_r] * s_sq.unsqueeze(0)).to(dtype)
        if not (torch.isfinite(a_e).all() and torch.isfinite(b_e).all()):
            tot_after += mse_b
            continue
        pred = (x32 @ a_e.float().T) @ b_e.float().T
        mse_a = float((dy - pred).pow(2).mean().item())
        if mse_a < 0.97 * mse_b:
            a_all[e] = a_e
            b_all[e] = b_e
            tot_after += mse_a
            accepted += 1
        else:
            tot_after += mse_b

    if accepted == 0:
        return None, {"accepted_experts": 0.0, "total_experts": float(e_cnt), "rel_reduction": 0.0}
    comp = FrankMoEOuterCompensator(a_all.cpu(), b_all.cpu())
    return comp, {
        "accepted_experts": float(accepted),
        "total_experts": float(e_cnt),
        "initial_mse": tot_before / max(1, e_cnt),
        "final_mse": tot_after / max(1, e_cnt),
        "rel_reduction": (tot_before - tot_after) / max(tot_before, 1e-18),
    }
