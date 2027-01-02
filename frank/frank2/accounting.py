"""Frank2 (`FRK2`) Exact Bit/Byte Accounting & Distortion Metrics (Law 8).

Every stored byte — weight payload, inline/block scales, row scales, MoE shared
means, low-rank SVD factors, sparse outliers + indices, transform metadata, and
alignment padding — MUST be accounted for in `ByteLedger` and verified against
the actual stored tensors via `assert_matches_tensors(...)`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, Optional
import torch

SHANNON_DB_PER_BIT = 20.0 * math.log10(2.0)  # 6.020599913279624 dB / bit


def shannon_gaussian_sqnr_db(bpw: float) -> float:
    """Rate-distortion upper bound for an i.i.d. Gaussian source: 10*log10(2^(2*R))."""
    if not math.isfinite(bpw) or bpw < 0.0:
        raise ValueError(f"bpw must be finite and >= 0, got {bpw}")
    return SHANNON_DB_PER_BIT * float(bpw)


def count_tensor_bytes(tensors: Iterable[torch.Tensor]) -> int:
    """Exact byte count across an iterable of tensors (elements * element_size)."""
    total = 0
    for t in tensors:
        if t is not None:
            total += int(t.numel()) * int(t.element_size())
    return total


@dataclass(frozen=True)
class ByteLedger:
    """Exact breakdown of every stored byte for a Frank2 tensor or model (Law 8)."""

    weight_payload_bytes: int = 0
    group_scale_bytes: int = 0
    row_scale_bytes: int = 0
    shared_mean_bytes: int = 0
    lowrank_svd_bytes: int = 0
    sparse_outlier_bytes: int = 0
    transform_meta_bytes: int = 0
    alignment_pad_bytes: int = 0

    def __post_init__(self) -> None:
        for fname in (
            "weight_payload_bytes",
            "group_scale_bytes",
            "row_scale_bytes",
            "shared_mean_bytes",
            "lowrank_svd_bytes",
            "sparse_outlier_bytes",
            "transform_meta_bytes",
            "alignment_pad_bytes",
        ):
            val = getattr(self, fname)
            if not isinstance(val, int) or val < 0:
                raise ValueError(f"ByteLedger.{fname} must be a non-negative int, got {val!r}")

    @property
    def unpadded_bytes(self) -> int:
        return (
            self.weight_payload_bytes
            + self.group_scale_bytes
            + self.row_scale_bytes
            + self.shared_mean_bytes
            + self.lowrank_svd_bytes
            + self.sparse_outlier_bytes
            + self.transform_meta_bytes
        )

    @property
    def total_bytes(self) -> int:
        return self.unpadded_bytes + self.alignment_pad_bytes

    @property
    def overhead_bytes(self) -> int:
        """All non-weight-payload bytes (scales + auxiliary + metadata + padding)."""
        return self.total_bytes - self.weight_payload_bytes

    def effective_bpw(self, num_params: int) -> float:
        if num_params <= 0:
            raise ValueError(f"num_params must be > 0, got {num_params}")
        return 8.0 * float(self.total_bytes) / float(num_params)

    def unpadded_bpw(self, num_params: int) -> float:
        if num_params <= 0:
            raise ValueError(f"num_params must be > 0, got {num_params}")
        return 8.0 * float(self.unpadded_bytes) / float(num_params)

    def merge(self, other: "ByteLedger") -> "ByteLedger":
        return ByteLedger(
            weight_payload_bytes=self.weight_payload_bytes + other.weight_payload_bytes,
            group_scale_bytes=self.group_scale_bytes + other.group_scale_bytes,
            row_scale_bytes=self.row_scale_bytes + other.row_scale_bytes,
            shared_mean_bytes=self.shared_mean_bytes + other.shared_mean_bytes,
            lowrank_svd_bytes=self.lowrank_svd_bytes + other.lowrank_svd_bytes,
            sparse_outlier_bytes=self.sparse_outlier_bytes + other.sparse_outlier_bytes,
            transform_meta_bytes=self.transform_meta_bytes + other.transform_meta_bytes,
            alignment_pad_bytes=self.alignment_pad_bytes + other.alignment_pad_bytes,
        )

    def __add__(self, other: "ByteLedger") -> "ByteLedger":
        return self.merge(other)

    def assert_matches_tensors(
        self,
        tensors: Iterable[torch.Tensor],
        extra_scalar_bytes: int = 0,
    ) -> None:
        """Hard Law-8 audit: verify ledger.total_bytes == actual stored tensor + scalar bytes."""
        actual = count_tensor_bytes(tensors) + int(extra_scalar_bytes)
        if self.total_bytes != actual:
            raise AssertionError(
                f"[Frank2 Law 8: HONEST_ZERO_FREE_METADATA_BPW] ByteLedger mismatch: "
                f"ledger.total_bytes={self.total_bytes} != actual_stored_bytes={actual} "
                f"(tensors={actual - int(extra_scalar_bytes)}, extra_scalar_bytes={extra_scalar_bytes})"
            )

    def to_dict(self, num_params: Optional[int] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "weight_payload_bytes": self.weight_payload_bytes,
            "group_scale_bytes": self.group_scale_bytes,
            "row_scale_bytes": self.row_scale_bytes,
            "shared_mean_bytes": self.shared_mean_bytes,
            "lowrank_svd_bytes": self.lowrank_svd_bytes,
            "sparse_outlier_bytes": self.sparse_outlier_bytes,
            "transform_meta_bytes": self.transform_meta_bytes,
            "alignment_pad_bytes": self.alignment_pad_bytes,
            "unpadded_bytes": self.unpadded_bytes,
            "total_bytes": self.total_bytes,
        }
        if num_params is not None and num_params > 0:
            out["num_params"] = int(num_params)
            out["effective_bpw"] = self.effective_bpw(num_params)
            out["unpadded_bpw"] = self.unpadded_bpw(num_params)
            out["overhead_bpw"] = 8.0 * float(self.overhead_bytes) / float(num_params)
        return out


@dataclass(frozen=True)
class QuantMetrics:
    """Standardized distortion + rate-efficiency metrics for a quantized tensor."""

    num_params: int
    total_bytes: int
    effective_bpw: float
    sqnr_db: float
    shannon_bound_db: float
    shannon_gap_db: float
    mse: float
    rmse: float
    max_err: float
    rel_l2_err: float
    encode_ms: float = 0.0
    decode_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_params": self.num_params,
            "total_bytes": self.total_bytes,
            "effective_bpw": self.effective_bpw,
            "sqnr_db": self.sqnr_db,
            "shannon_bound_db": self.shannon_bound_db,
            "shannon_gap_db": self.shannon_gap_db,
            "mse": self.mse,
            "rmse": self.rmse,
            "max_err": self.max_err,
            "rel_l2_err": self.rel_l2_err,
            "encode_ms": self.encode_ms,
            "decode_ms": self.decode_ms,
        }


def compute_sqnr_db(w_ref: torch.Tensor, w_hat: torch.Tensor) -> float:
    """Exact FP64-accumulated SQNR in dB: 10 * log10(||W||_F^2 / ||W - W_hat||_F^2)."""
    if w_ref.shape != w_hat.shape:
        raise ValueError(f"Shape mismatch: w_ref={tuple(w_ref.shape)} vs w_hat={tuple(w_hat.shape)}")
    ref_f64 = w_ref.detach().to(dtype=torch.float64)
    hat_f64 = w_hat.detach().to(device=ref_f64.device, dtype=torch.float64)
    diff = ref_f64 - hat_f64
    sig_pow = float(ref_f64.pow(2).sum().item())
    err_pow = float(diff.pow(2).sum().item())
    if err_pow == 0.0:
        return float("inf")
    if sig_pow == 0.0:
        return float("-inf")
    return 10.0 * math.log10(sig_pow / err_pow)


def evaluate_quantization(
    w_ref: torch.Tensor,
    w_hat: torch.Tensor,
    ledger: ByteLedger,
    *,
    encode_ms: float = 0.0,
    decode_ms: float = 0.0,
) -> QuantMetrics:
    """Compute exact SQNR, Shannon gap, MSE, max error, and honest effective bpw."""
    if w_ref.shape != w_hat.shape:
        raise ValueError(f"Shape mismatch: w_ref={tuple(w_ref.shape)} vs w_hat={tuple(w_hat.shape)}")
    num_params = int(w_ref.numel())
    ref_f64 = w_ref.detach().to(dtype=torch.float64)
    hat_f64 = w_hat.detach().to(device=ref_f64.device, dtype=torch.float64)
    diff = ref_f64 - hat_f64
    sig_pow = float(ref_f64.pow(2).sum().item())
    err_pow = float(diff.pow(2).sum().item())
    mse = err_pow / float(max(1, num_params))
    rmse = math.sqrt(mse)
    max_err = float(diff.abs().amax().item()) if num_params > 0 else 0.0
    if err_pow == 0.0:
        sqnr_db = float("inf")
        rel_l2 = 0.0
    elif sig_pow == 0.0:
        sqnr_db = float("-inf")
        rel_l2 = float("inf")
    else:
        sqnr_db = 10.0 * math.log10(sig_pow / err_pow)
        rel_l2 = math.sqrt(err_pow / sig_pow)

    bpw = ledger.effective_bpw(num_params)
    shannon = shannon_gaussian_sqnr_db(bpw)
    gap = shannon - sqnr_db if math.isfinite(sqnr_db) else 0.0
    return QuantMetrics(
        num_params=num_params,
        total_bytes=ledger.total_bytes,
        effective_bpw=bpw,
        sqnr_db=sqnr_db,
        shannon_bound_db=shannon,
        shannon_gap_db=gap,
        mse=mse,
        rmse=rmse,
        max_err=max_err,
        rel_l2_err=rel_l2,
        encode_ms=float(encode_ms),
        decode_ms=float(decode_ms),
    )
