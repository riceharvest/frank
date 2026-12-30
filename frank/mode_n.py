"""Frank Mode-N: NVFP4 (4/6 + ±2 ULP ScaleSearch) & Portable uint4b8 INT4 Twin.

Mode-N NVFP4 (4.50 bpw):
  - E2M1 4-bit floating-point payload ([-6, 6]), G=16 microblocks nested inside G=32 superblocks.
  - Unsigned E4M3FN block scales (UE4M3, codes 0..126, max=448.0) per 16 elements.
  - Shared FP32 global scale s_global = max(|W|) / (6 * 448), shared across fused projections.
  - Offline Four-Over-Six (tau in {4.0, 6.0}) + +/-2 ULP UE4M3 ScaleSearch.

Mode-N-INT4 Portable Twin (uint4b8, G=128 or G=32, 4.125-4.50 bpw):
  - For Hopper / Ada / Ampere / Intel Xe2 GPUs lacking native FP4 MMA.
  - Symmetric 4-bit signed values in [-7, 7] stored as uint4b8 (q + 8 in [1, 15]).
  - FP16 group scales with MSE clip-ratio search alpha in [0.80, 1.00].
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import torch

from .laws import (
    FrankMode,
    assert_finite_weight,
    assert_nested_group_geometry,
)

# Exact E2M1 positive levels (codes 0..7) and signed levels (codes 0..15)
E2M1_POS_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)
E2M1_ALL_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
# Exact midpoints between adjacent positive E2M1 levels (round-to-nearest-even ties handled cleanly)
E2M1_THRESHOLDS = torch.tensor(
    [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32
)

NVFP4_MAX_VAL = 6.0
UE4M3_MAX_VAL = 448.0


def _build_ue4m3_table() -> torch.Tensor:
    """Exact non-negative FP8 E4M3FN lookup table (codes 0..126, max=448.0).

    Encoding (E4M3FN, sign=0):
      - exp == 0: subnormal = (mant / 8) * 2^-6 = mant * 2^-9
      - 1 <= exp <= 15 (except exp=15, mant=7 which is NaN):
        normal = (1 + mant / 8) * 2^(exp - 7)
    Strictly increasing from 0.0 (code 0) to 448.0 (code 126).
    """
    vals = []
    for code in range(127):  # 0..126 inclusive (127 = 0x7F is NaN in E4M3FN)
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            v = (mant / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32)


UE4M3_TABLE = _build_ue4m3_table()  # shape [127], strictly monotonic, UE4M3_TABLE[126] == 448.0
# Midpoints between consecutive UE4M3 levels for exact nearest-code encoding
UE4M3_MIDPOINTS = 0.5 * (UE4M3_TABLE[:-1] + UE4M3_TABLE[1:])

_DEVICE_UE4M3_TABLES: Dict[torch.device, torch.Tensor] = {}
_DEVICE_E2M1_TABLES: Dict[torch.device, torch.Tensor] = {}


def _get_ue4m3_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return UE4M3_TABLE
    tbl = _DEVICE_UE4M3_TABLES.get(device)
    if tbl is None:
        tbl = UE4M3_TABLE.to(device=device)
        _DEVICE_UE4M3_TABLES[device] = tbl
    return tbl


def _get_e2m1_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return E2M1_ALL_VALUES
    tbl = _DEVICE_E2M1_TABLES.get(device)
    if tbl is None:
        tbl = E2M1_ALL_VALUES.to(device=device)
        _DEVICE_E2M1_TABLES[device] = tbl
    return tbl


def encode_ue4m3(x: torch.Tensor) -> torch.Tensor:
    """Encode non-negative float tensor into UE4M3 uint8 codes in [0, 126]."""
    mid = UE4M3_MIDPOINTS.to(device=x.device, dtype=torch.float32)
    x_clamped = x.to(torch.float32).clamp(min=0.0, max=UE4M3_MAX_VAL)
    codes = torch.bucketize(x_clamped, mid, right=False)
    return codes.to(torch.uint8)


def decode_ue4m3(codes: torch.Tensor, validate: bool = True) -> torch.Tensor:
    """Decode UE4M3 uint8 codes in [0, 126] to float32 values."""
    if codes.dtype != torch.uint8:
        raise TypeError(f"UE4M3 codes must be uint8, got {codes.dtype}")
    if validate and (codes > 126).any():
        raise ValueError("UE4M3 codes contain invalid code > 126 (NaN/negative sign bit)")
    tbl = _get_ue4m3_table(codes.device)
    return tbl[codes.to(torch.int32)]


def nextafter_ue4m3(codes: torch.Tensor, delta: int) -> torch.Tensor:
    """Shift UE4M3 codes by `delta` ULPs, clamped to valid positive finite range [1, 126]
    (preserving code 0 only if delta == 0 and code == 0).
    """
    shifted = codes.to(torch.int32) + int(delta)
    # Keep minimum positive representable code 1 when shifting non-zero or positive delta
    min_code = torch.where((codes == 0) & (delta == 0), 0, 1).to(torch.int32)
    return torch.maximum(shifted, min_code).clamp(max=126).to(torch.uint8)


def quantize_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize float tensor to 4-bit E2M1 codes (uint8 in [0, 15])."""
    thr = E2M1_THRESHOLDS.to(device=x.device, dtype=torch.float32)
    xf = x.to(torch.float32)
    sign = (xf < 0).to(torch.uint8) << 3
    ax = xf.abs()
    # Tie-breaking on exact midpoints: round to even index for standard IEEE-like RTN
    mag = torch.bucketize(ax, thr, right=False).to(torch.uint8)
    # If ax equals exact threshold, bucketize(right=False) picks lower index;
    # for tie-to-even, bump odd lower index when exact tie occurs
    for idx in (1, 3, 5):  # odd indices whose tie should round up to even (2, 4, 6)
        exact_tie = ax == thr[idx]
        mag = torch.where(exact_tie, torch.tensor(idx + 1, dtype=torch.uint8, device=x.device), mag)
    # Canonicalize -0.0 to +0.0 (code 0)
    code = torch.where(mag == 0, torch.zeros_like(mag), sign | mag)
    return code


def decode_e2m1_codes(codes: torch.Tensor) -> torch.Tensor:
    """Decode 4-bit E2M1 codes (uint8 in [0, 15]) to float32."""
    tbl = _get_e2m1_table(codes.device)
    return tbl[(codes & 0xF).to(torch.int32)]


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 nibbles [..., K] (even K) into [..., K // 2] uint8 (low nibble first)."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for nibble packing, got {codes.shape[-1]}")
    c = codes.to(torch.uint8) & 0xF
    low = c[..., 0::2]
    high = c[..., 1::2]
    return (low | (high << 4)).contiguous()


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [..., K // 2] uint8 into [..., K] uint8 nibbles in [0, 15]."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {packed.dtype}")
    low = packed & 0xF
    high = (packed >> 4) & 0xF
    out = torch.stack((low, high), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return out.contiguous()


def snap_nvfp4_divisor(amax: float, s_global_raw: float) -> float:
    """QUASAR (2608.13966) `ct_divisor_snap`: snap FP32 global scale `s_global` cleanly to
    an exact `UE4M3 x E2M1` representable grid divisor (0 B runtime overhead).
    """
    if amax <= 0.0 or s_global_raw <= 0.0 or not math.isfinite(s_global_raw):
        return float(s_global_raw)
    target_ue = float(UE4M3_TABLE[-1].item())  # 448.0 exact
    snapped = float(amax) / (NVFP4_MAX_VAL * target_ue)
    if snapped <= 0.0 or not math.isfinite(snapped):
        return float(s_global_raw)
    if (float(amax) / (NVFP4_MAX_VAL * snapped)) > UE4M3_MAX_VAL:
        snapped = math.nextafter(snapped, float("inf"))
    return float(snapped)


def compute_shared_s_global(tensors: Sequence[torch.Tensor], ct_divisor_snap: bool = False) -> float:
    """Compute one canonical FP32 s_global shared across a fused projection group
    (QKV, GateUp, GDN in_proj_qkvz) enforcing Law 4.
    """
    if not tensors:
        raise ValueError("tensors must be non-empty")
    max_abs = 0.0
    for t in tensors:
        assert_finite_weight(t, "fused_weight")
        val = float(t.abs().max().item())
        if val > max_abs:
            max_abs = val
    if max_abs == 0.0:
        return 1.0
    raw = float(max_abs / (NVFP4_MAX_VAL * UE4M3_MAX_VAL))
    return snap_nvfp4_divisor(max_abs, raw) if ct_divisor_snap else raw


@dataclass
class NVFP4Tensor:
    """Quantized Mode-N NVFP4 weight tensor (stock Blackwell MMA layout, 4.50 bpw)."""

    w_packed: torch.Tensor  # [N, K // 2] uint8
    w_scales: torch.Tensor  # [N, K // 16] uint8 (UE4M3)
    s_global: float
    shape: Tuple[int, int]
    fusion_group: int = 0
    group_size: int = 16
    superblock_size: int = 32
    mode: FrankMode = FrankMode.MODE_N_NVFP4

    @property
    def payload_and_scales_bytes(self) -> int:
        return int(self.w_packed.numel() + self.w_scales.numel() + 4)

    @property
    def effective_bpw(self) -> float:
        n, k = self.shape
        return 8.0 * (self.w_packed.numel() + self.w_scales.numel()) / float(n * k)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_nvfp4(self, dtype=dtype)


def quantize_nvfp4_rtn(
    weight: torch.Tensor,
    s_global: Optional[float] = None,
    fusion_group: int = 0,
) -> NVFP4Tensor:
    """Baseline naive RTN NVFP4 (tau=6.0, delta=0) for comparison against 4/6+ScaleSearch."""
    assert_finite_weight(weight, "weight")
    if weight.ndim != 2:
        raise ValueError(f"NVFP4 weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    wf = weight.to(torch.float32)
    sg = compute_shared_s_global([wf]) if s_global is None else float(s_global)
    if sg <= 0.0 or not torch.isfinite(torch.tensor(sg)):
        raise ValueError(f"s_global must be positive finite, got {sg}")

    blocks = wf.reshape(n, k // 16, 16)
    amax = blocks.abs().amax(dim=-1)  # [N, K//16]
    raw_scale = amax / (NVFP4_MAX_VAL * sg)
    scale_codes = encode_ue4m3(raw_scale)
    # Prevent zero scale on non-zero block
    nonzero_blk = amax > 0.0
    scale_codes = torch.where(nonzero_blk & (scale_codes == 0), torch.ones_like(scale_codes), scale_codes)
    scales_f = decode_ue4m3(scale_codes) * sg  # [N, K//16]

    safe_scales = torch.where(scales_f > 0.0, scales_f, torch.ones_like(scales_f)).unsqueeze(-1)
    q_codes = quantize_e2m1_codes(blocks / safe_scales)
    q_codes = torch.where(nonzero_blk.unsqueeze(-1), q_codes, torch.zeros_like(q_codes))
    w_packed = pack_nibbles(q_codes.reshape(n, k))

    return NVFP4Tensor(
        w_packed=w_packed,
        w_scales=scale_codes.contiguous(),
        s_global=sg,
        shape=(n, k),
        fusion_group=fusion_group,
    )


def quantize_nvfp4(
    weight: torch.Tensor,
    s_global: Optional[float] = None,
    fusion_group: int = 0,
    hessian_diag: Optional[torch.Tensor] = None,
    hessian_blocks: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    taus: Sequence[float] = (4.0, 6.0),
    ulp_deltas: Sequence[int] = (-2, -1, 0, 1, 2),
    ct_divisor_snap: bool = True,
) -> NVFP4Tensor:
    """Mode-N NVFP4 with offline Four-Over-Six (4/6) + +/-2 ULP ScaleSearch.

    Minimizes either L2 error (zero-calib) or curvature-weighted error
    D_G[i] * (w_b - w_hat_b)^T H_bb (w_b - w_hat_b) over all candidate UE4M3 block scales.
    When `row_fisher` (diagonal output Fisher D_G = E[g_i^2], from EXL3-KFC/KronQ) is
    supplied and `s_global` is not externally pinned, jointly optimizes the shared FP32
    `s_global` over candidate dynamic-range scales so high-Fisher sensitive rows get
    priority UE4M3 precision at +0 B runtime cost.
    Emits 100% stock Blackwell MMA NVFP4 layout (4.50 bpw).
    """
    assert_finite_weight(weight, "weight")
    if weight.ndim != 2:
        raise ValueError(f"NVFP4 weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    wf = weight.to(torch.float32)

    rf: Optional[torch.Tensor] = None
    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        rf = row_fisher.to(device=wf.device, dtype=torch.float32)

    base_sg = (
        compute_shared_s_global([wf], ct_divisor_snap=ct_divisor_snap)
        if s_global is None
        else float(s_global)
    )
    if base_sg <= 0.0 or not torch.isfinite(torch.tensor(base_sg)):
        raise ValueError(f"s_global must be positive finite, got {base_sg}")

    num_blocks = k // 16
    blocks = wf.reshape(n, num_blocks, 16)
    amax = blocks.abs().amax(dim=-1)  # [N, B]
    nonzero_blk = amax > 0.0

    h_diag_blk: Optional[torch.Tensor] = None
    if hessian_diag is not None:
        assert_finite_weight(hessian_diag, "hessian_diag")
        if hessian_diag.shape != (k,):
            raise ValueError(f"hessian_diag must have shape ({k},), got {tuple(hessian_diag.shape)}")
        h_diag_blk = hessian_diag.to(device=wf.device, dtype=torch.float32).clamp(min=0.0).reshape(1, num_blocks, 16)

    h_full_blk: Optional[torch.Tensor] = None
    if hessian_blocks is not None:
        assert_finite_weight(hessian_blocks, "hessian_blocks")
        if hessian_blocks.shape != (num_blocks, 16, 16):
            raise ValueError(
                f"hessian_blocks must have shape ({num_blocks}, 16, 16), got {tuple(hessian_blocks.shape)}"
            )
        h_full_blk = hessian_blocks.to(device=wf.device, dtype=torch.float32)

    def _solve_for_sg(sg_val: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        best_err = torch.full((n, num_blocks), float("inf"), device=wf.device, dtype=torch.float32)
        best_scale_codes = torch.zeros((n, num_blocks), device=wf.device, dtype=torch.uint8)
        best_q_codes = torch.zeros((n, num_blocks, 16), device=wf.device, dtype=torch.uint8)

        for tau in taus:
            base_codes = encode_ue4m3(amax / (float(tau) * sg_val))
            base_codes = torch.where(nonzero_blk & (base_codes == 0), torch.ones_like(base_codes), base_codes)
            for delta in ulp_deltas:
                cand_codes = nextafter_ue4m3(base_codes, int(delta))
                cand_codes = torch.where(nonzero_blk, cand_codes, torch.zeros_like(cand_codes))
                cand_scales = decode_ue4m3(cand_codes) * sg_val  # [N, B]
                safe_s = torch.where(cand_scales > 0.0, cand_scales, torch.ones_like(cand_scales)).unsqueeze(-1)
                q_codes = quantize_e2m1_codes(blocks / safe_s)
                q_codes = torch.where(nonzero_blk.unsqueeze(-1), q_codes, torch.zeros_like(q_codes))
                w_hat = decode_e2m1_codes(q_codes) * cand_scales.unsqueeze(-1)
                diff = blocks - w_hat  # [N, B, 16]

                if h_full_blk is not None:
                    hd = torch.einsum("nbi,bij->nbj", diff, h_full_blk)
                    err = (diff * hd).sum(dim=-1)
                elif h_diag_blk is not None:
                    err = (diff * diff * h_diag_blk).sum(dim=-1)
                else:
                    err = (diff * diff).sum(dim=-1)

                improved = err < best_err
                best_err = torch.where(improved, err, best_err)
                best_scale_codes = torch.where(improved, cand_codes, best_scale_codes)
                best_q_codes = torch.where(improved.unsqueeze(-1), q_codes, best_q_codes)
        return best_err, best_scale_codes, best_q_codes

    # When s_global is free and ct_divisor_snap=True (and no row_fisher sweep), check exact
    # snapped UE4M3 x E2M1 grid divisors (448, 384, 320) and pick the lowest-error grid!
    if rf is None and s_global is None and ct_divisor_snap and float(amax.max().item()) > 0.0:
        max_w = float(amax.max().item())
        snap_cands = [base_sg]
        for ue_lvl in (448.0, 384.0, 320.0):
            cand = max_w / (NVFP4_MAX_VAL * ue_lvl)
            if cand > 0.0 and math.isfinite(cand) and cand not in snap_cands:
                snap_cands.append(cand)
        best_total = float("inf")
        sg = base_sg
        best_scale_codes = None
        best_q_codes = None
        for sg_cand in snap_cands:
            err_mat, sc, qc = _solve_for_sg(sg_cand)
            tot = float(err_mat.sum().item())
            if tot < best_total:
                best_total = tot
                sg = sg_cand
                best_scale_codes = sc
                best_q_codes = qc
        assert best_scale_codes is not None and best_q_codes is not None
    elif rf is not None and s_global is None and float(amax.max().item()) > 0.0:
        row_max = amax.amax(dim=-1)  # [N]
        rf_sum = float(rf.sum().item())
        cand_sgs = [base_sg]
        if rf_sum > 0.0:
            hot_mask = rf >= rf.mean()
            if hot_mask.any():
                hot_max = float(row_max[hot_mask].max().item())
                if hot_max > 0.0:
                    cand_sgs.append(hot_max / (NVFP4_MAX_VAL * UE4M3_MAX_VAL))
                    cand_sgs.append(hot_max / (NVFP4_MAX_VAL * 256.0))
            for mult in (0.5, 0.25, 0.1, 0.02):
                cand_sgs.append(base_sg * mult)
        best_total = float("inf")
        best_sg = base_sg
        best_sc = None
        best_qc = None
        for sg_cand in cand_sgs:
            if sg_cand <= 0.0 or not torch.isfinite(torch.tensor(sg_cand)):
                continue
            err_mat, sc, qc = _solve_for_sg(sg_cand)
            total_obj = float((err_mat.sum(dim=-1) * rf).sum().item())
            if total_obj < best_total:
                best_total = total_obj
                best_sg = sg_cand
                best_sc = sc
                best_qc = qc
        assert best_sc is not None and best_qc is not None
        sg = best_sg
        best_scale_codes = best_sc
        best_q_codes = best_qc
    else:
        sg = base_sg
        _, best_scale_codes, best_q_codes = _solve_for_sg(sg)

    w_packed = pack_nibbles(best_q_codes.reshape(n, k))
    return NVFP4Tensor(
        w_packed=w_packed,
        w_scales=best_scale_codes.contiguous(),
        s_global=sg,
        shape=(n, k),
        fusion_group=fusion_group,
    )


def quantize_nvfp4_fused_group(
    weights: Dict[str, torch.Tensor],
    fusion_group: int,
    hessian_diag: Optional[torch.Tensor] = None,
    row_fishers: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, NVFP4Tensor]:
    """Quantize a runtime-fused projection group (e.g., Q/K/V or Gate/Up) sharing
    one canonical FP32 s_global (Law 4), optionally weighted by per-projection row_fisher.

    When `row_fishers` is provided, jointly optimizes the single shared `s_global`
    over the concatenated fused-group weights and concatenated `row_fishers` so all
    members share one exact FP32 `s_global` while protecting high-Fisher rows.
    """
    if fusion_group <= 0:
        raise ValueError(f"fusion_group must be > 0, got {fusion_group}")
    if not weights:
        raise ValueError("weights must be non-empty")

    if row_fishers:
        w_list = []
        rf_list = []
        for name, w in weights.items():
            assert_finite_weight(w, name)
            if w.ndim != 2:
                raise ValueError(f"Fused weight {name!r} must be 2D [N, K], got {tuple(w.shape)}")
            w_list.append(w.to(torch.float32))
            if name in row_fishers and row_fishers[name] is not None:
                rf_m = row_fishers[name]
                assert_finite_weight(rf_m, f"row_fishers[{name!r}]")
                if rf_m.shape != (w.shape[0],):
                    raise ValueError(
                        f"row_fishers[{name!r}] shape {tuple(rf_m.shape)} != ({w.shape[0]},)"
                    )
                if (rf_m < 0).any():
                    raise ValueError(f"row_fishers[{name!r}] must be non-negative")
                rf_list.append(rf_m.to(device=w.device, dtype=torch.float32))
            else:
                rf_list.append(torch.ones((w.shape[0],), device=w.device, dtype=torch.float32))
        w_cat = torch.cat(w_list, dim=0)
        rf_cat = torch.cat(rf_list, dim=0)
        sg = quantize_nvfp4(w_cat, s_global=None, hessian_diag=hessian_diag, row_fisher=rf_cat).s_global
    else:
        sg = compute_shared_s_global(list(weights.values()))

    return {
        name: quantize_nvfp4(
            w,
            s_global=sg,
            fusion_group=fusion_group,
            hessian_diag=hessian_diag,
            row_fisher=row_fishers.get(name) if row_fishers else None,
        )
        for name, w in weights.items()
    }


def dequantize_nvfp4(
    qtensor: NVFP4Tensor,
    dtype: torch.dtype = torch.float32,
    validate: bool = True,
) -> torch.Tensor:
    """Dequantize a Mode-N NVFP4Tensor back to dense float tensor."""
    n, k = qtensor.shape
    codes = unpack_nibbles(qtensor.w_packed).reshape(n, k // 16, 16)
    vals = decode_e2m1_codes(codes)
    scales = decode_ue4m3(qtensor.w_scales, validate=validate).unsqueeze(-1) * float(qtensor.s_global)
    out = (vals * scales).reshape(n, k)
    return out.to(dtype)


# =============================================================================
# Portable Mode-N-INT4 Twin (`uint4b8`, G=128 or G=32, FP16 scales)
# =============================================================================


@dataclass
class INT4Uint4b8Tensor:
    """Portable Mode-N-INT4 uint4b8 weight tensor for Hopper / Ada / Ampere / Xe2."""

    w_packed: torch.Tensor  # [N, K // 2] uint8 (2x uint4b8 nibbles)
    w_scales: torch.Tensor  # [N, K // group_size] float16
    shape: Tuple[int, int]
    group_size: int = 128
    fusion_group: int = 0
    mode: FrankMode = FrankMode.MODE_N_INT4_G128

    @property
    def effective_bpw(self) -> float:
        n, k = self.shape
        return 8.0 * (self.w_packed.numel() + self.w_scales.numel() * 2) / float(n * k)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_int4_uint4b8(self, dtype=dtype)


def quantize_int4_uint4b8(
    weight: torch.Tensor,
    group_size: int = 128,
    fusion_group: int = 0,
    clip_alphas: Sequence[float] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
    hessian_diag: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
) -> INT4Uint4b8Tensor:
    """Quantize 2D weight [N, K] to symmetric uint4b8 INT4 with MSE clip search.

    Signed levels are in [-8, 7], stored with +8 bias as uint4b8 in [0, 15]
    (symmetric zero-point = 8). Avoids E2M1 LUT overhead on GPUs without FP4 MMA.
    """
    assert_finite_weight(weight, "weight")
    if weight.ndim != 2:
        raise ValueError(f"INT4 weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    if group_size not in (32, 64, 128):
        raise ValueError(f"group_size must be one of (32, 64, 128), got {group_size}")
    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")

    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")

    wf = weight.to(torch.float32)
    num_groups = k // group_size
    blocks = wf.reshape(n, num_groups, group_size)
    amax = blocks.abs().amax(dim=-1)  # [N, G]
    nonzero_blk = amax > 0.0

    h_diag_blk: Optional[torch.Tensor] = None
    if hessian_diag is not None:
        assert_finite_weight(hessian_diag, "hessian_diag")
        if hessian_diag.shape != (k,):
            raise ValueError(f"hessian_diag must have shape ({k},), got {tuple(hessian_diag.shape)}")
        h_diag_blk = hessian_diag.to(device=wf.device, dtype=torch.float32).clamp(min=0.0).reshape(1, num_groups, group_size)

    best_err = torch.full((n, num_groups), float("inf"), device=wf.device, dtype=torch.float32)
    best_scales = torch.zeros((n, num_groups), device=wf.device, dtype=torch.float16)
    best_q = torch.full((n, num_groups, group_size), 8, device=wf.device, dtype=torch.uint8)

    fp16_min_pos = float(torch.finfo(torch.float16).tiny)

    for alpha in clip_alphas:
        s_fp32 = (amax * float(alpha) / 7.0).clamp(min=0.0, max=float(torch.finfo(torch.float16).max))
        s_fp16 = s_fp32.to(torch.float16)
        s_f = s_fp16.to(torch.float32)
        s_f = torch.where(nonzero_blk & (s_f == 0.0), torch.full_like(s_f, fp16_min_pos), s_f)
        s_fp16 = s_f.to(torch.float16)

        safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f)).unsqueeze(-1)
        q_signed = torch.round(blocks / safe_s).clamp(-8, 7)
        q_signed = torch.where(nonzero_blk.unsqueeze(-1), q_signed, torch.zeros_like(q_signed))
        w_hat = q_signed * s_f.unsqueeze(-1)
        diff = blocks - w_hat
        if h_diag_blk is not None:
            err = (diff * diff * h_diag_blk).sum(dim=-1)
        else:
            err = (diff * diff).sum(dim=-1)

        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_scales = torch.where(improved, s_fp16, best_scales)
        best_q = torch.where(improved.unsqueeze(-1), (q_signed + 8).to(torch.uint8), best_q)

    w_packed = pack_nibbles(best_q.reshape(n, k))
    return INT4Uint4b8Tensor(
        w_packed=w_packed,
        w_scales=best_scales.contiguous(),
        shape=(n, k),
        group_size=group_size,
        fusion_group=fusion_group,
    )


def dequantize_int4_uint4b8(
    qtensor: INT4Uint4b8Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Dequantize portable Mode-N-INT4 uint4b8 tensor to dense float tensor."""
    n, k = qtensor.shape
    g = qtensor.group_size
    q_u8 = unpack_nibbles(qtensor.w_packed).reshape(n, k // g, g)
    q_signed = q_u8.to(torch.float32) - 8.0
    scales = qtensor.w_scales.to(torch.float32).unsqueeze(-1)
    return (q_signed * scales).reshape(n, k).to(dtype)
