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
_DEVICE_UE4M3_MIDPOINTS: Dict[torch.device, torch.Tensor] = {}
_DEVICE_E2M1_TABLES: Dict[torch.device, torch.Tensor] = {}
_DEVICE_E2M1_THRESHOLDS: Dict[torch.device, torch.Tensor] = {}
_HAS_NATIVE_FP8_E4M3FN = hasattr(torch, "float8_e4m3fn")


def _get_ue4m3_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return UE4M3_TABLE
    tbl = _DEVICE_UE4M3_TABLES.get(device)
    if tbl is None:
        tbl = UE4M3_TABLE.to(device=device)
        _DEVICE_UE4M3_TABLES[device] = tbl
    return tbl


def _get_ue4m3_midpoints(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return UE4M3_MIDPOINTS
    tbl = _DEVICE_UE4M3_MIDPOINTS.get(device)
    if tbl is None:
        tbl = UE4M3_MIDPOINTS.to(device=device)
        _DEVICE_UE4M3_MIDPOINTS[device] = tbl
    return tbl


def _get_e2m1_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return E2M1_ALL_VALUES
    tbl = _DEVICE_E2M1_TABLES.get(device)
    if tbl is None:
        tbl = E2M1_ALL_VALUES.to(device=device)
        _DEVICE_E2M1_TABLES[device] = tbl
    return tbl


def _get_e2m1_thresholds(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return E2M1_THRESHOLDS
    tbl = _DEVICE_E2M1_THRESHOLDS.get(device)
    if tbl is None:
        tbl = E2M1_THRESHOLDS.to(device=device)
        _DEVICE_E2M1_THRESHOLDS[device] = tbl
    return tbl


def encode_ue4m3(x: torch.Tensor) -> torch.Tensor:
    """Encode non-negative float tensor into UE4M3 uint8 codes in [0, 126]."""
    x_clamped = x.to(torch.float32).clamp(min=0.0, max=UE4M3_MAX_VAL)
    if _HAS_NATIVE_FP8_E4M3FN:
        # Bit-exact hardware/native IEEE E4M3FN round-to-nearest-even (zero int64 bucketize!)
        return x_clamped.to(torch.float8_e4m3fn).view(torch.uint8)
    mid = _get_ue4m3_midpoints(x.device)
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


def _quantize_e2m1_pos_values(ax: torch.Tensor) -> torch.Tensor:
    """Bit-exact positive E2M1 round-to-nearest-even values without bucketize/int64."""
    v_lo = torch.round(ax * 2.0) * 0.5
    v_mid = torch.round(ax)
    v_hi = torch.where(ax <= 5.0, 4.0, 6.0)
    return torch.where(ax <= 2.0, v_lo, torch.where(ax <= 4.0, v_mid, v_hi))


def quantize_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize float tensor to 4-bit E2M1 codes (uint8 in [0, 15]) with exact tie-to-even."""
    xf = x.to(torch.float32)
    ax = xf.abs()
    m_lo = torch.round(ax * 2.0).to(torch.uint8)
    m_mid = (torch.round(ax).to(torch.uint8) + 2)
    m_hi = torch.where(ax <= 5.0, 6, 7).to(torch.uint8)
    mag = torch.where(ax <= 2.0, m_lo, torch.where(ax <= 4.0, m_mid, m_hi))
    sign = (xf < 0).to(torch.uint8) << 3
    return torch.where(mag == 0, torch.zeros_like(mag), sign | mag)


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
    _skip_finite_check: bool = False,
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
    if not _skip_finite_check:
        assert_finite_weight(weight, "weight")
    if weight.ndim != 2:
        raise ValueError(f"NVFP4 weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    rf: Optional[torch.Tensor] = None
    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        rf = row_fisher.to(device=weight.device, dtype=torch.float32)

    if hessian_diag is not None:
        assert_finite_weight(hessian_diag, "hessian_diag")
        if hessian_diag.shape != (k,):
            raise ValueError(f"hessian_diag must have shape ({k},), got {tuple(hessian_diag.shape)}")

    if hessian_blocks is not None:
        assert_finite_weight(hessian_blocks, "hessian_blocks")
        if hessian_blocks.shape != (k // 16, 16, 16):
            raise ValueError(
                f"hessian_blocks must have shape ({k // 16}, 16, 16), got {tuple(hessian_blocks.shape)}"
            )

    # Check fused Triton register-resident fast path (CUDA + Intel XPU)
    use_triton = (
        hessian_blocks is None
        and tuple(float(t) for t in taus) == (4.0, 6.0)
        and tuple(int(d) for d in ulp_deltas) == (-2, -1, 0, 1, 2)
        and weight.device.type in ("cuda", "xpu")
    )
    if use_triton:
        from .quant_triton import quant_triton_available, triton_quantize_nvfp4

        use_triton = quant_triton_available(weight.device)

    if use_triton:
        w_in = weight.detach().contiguous()
        max_w = float(w_in.abs().amax().item())
        if s_global is None:
            if max_w == 0.0:
                base_sg = 1.0
            else:
                raw_sg = float(max_w / (NVFP4_MAX_VAL * UE4M3_MAX_VAL))
                base_sg = snap_nvfp4_divisor(max_w, raw_sg) if ct_divisor_snap else raw_sg
        else:
            base_sg = float(s_global)
        if base_sg <= 0.0 or not math.isfinite(base_sg):
            raise ValueError(f"s_global must be positive finite, got {base_sg}")

        h_dev = hessian_diag.to(device=w_in.device, dtype=torch.float32).clamp(min=0.0) if hessian_diag is not None else None

        if rf is None and s_global is None and ct_divisor_snap and max_w > 0.0:
            snap_cands = [base_sg]
            for ue_lvl in (448.0, 384.0, 320.0):
                cand = max_w / (NVFP4_MAX_VAL * ue_lvl)
                if cand > 0.0 and math.isfinite(cand) and cand not in snap_cands:
                    snap_cands.append(cand)
            best_total = float("inf")
            sg = base_sg
            for sg_cand in snap_cands:
                _, _, err_mat = triton_quantize_nvfp4(
                    w_in, sg_cand, hessian_diag=h_dev, write_out=False, write_err=True
                )
                assert err_mat is not None
                tot = float(err_mat.sum().item())
                if tot < best_total:
                    best_total = tot
                    sg = sg_cand
            w_packed, best_scale_codes, _ = triton_quantize_nvfp4(
                w_in, sg, hessian_diag=h_dev, write_out=True, write_err=False
            )
        elif rf is not None and s_global is None and max_w > 0.0:
            row_max = w_in.abs().amax(dim=-1)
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
            sg = base_sg
            for sg_cand in cand_sgs:
                if sg_cand <= 0.0 or not math.isfinite(sg_cand):
                    continue
                _, _, err_mat = triton_quantize_nvfp4(
                    w_in, sg_cand, hessian_diag=h_dev, write_out=False, write_err=True
                )
                assert err_mat is not None
                total_obj = float((err_mat.sum(dim=-1) * rf).sum().item())
                if total_obj < best_total:
                    best_total = total_obj
                    sg = sg_cand
            w_packed, best_scale_codes, _ = triton_quantize_nvfp4(
                w_in, sg, hessian_diag=h_dev, write_out=True, write_err=False
            )
        else:
            sg = base_sg
            w_packed, best_scale_codes, _ = triton_quantize_nvfp4(
                w_in, sg, hessian_diag=h_dev, write_out=True, write_err=False
            )
        assert w_packed is not None and best_scale_codes is not None
        return NVFP4Tensor(
            w_packed=w_packed.contiguous(),
            w_scales=best_scale_codes.contiguous(),
            s_global=sg,
            shape=(n, k),
            fusion_group=fusion_group,
        )

    wf = weight.to(torch.float32)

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
        h_diag_blk = hessian_diag.to(device=wf.device, dtype=torch.float32).clamp(min=0.0).reshape(1, num_blocks, 16)

    h_full_blk: Optional[torch.Tensor] = None
    if hessian_blocks is not None:
        h_full_blk = hessian_blocks.to(device=wf.device, dtype=torch.float32)

    # Row-chunked PyTorch fallback: keeps peak memory O(chunk) and computes q_codes ONCE at end
    chunk_rows = max(1, min(n, max(1, 16_777_216 // max(1, k))))

    def _solve_for_sg(sg_val: float, need_codes: bool = True) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        out_err = torch.empty((n, num_blocks), device=wf.device, dtype=torch.float32)
        out_sc = torch.empty((n, num_blocks), device=wf.device, dtype=torch.uint8)
        out_packed = torch.empty((n, k // 2), device=wf.device, dtype=torch.uint8) if need_codes else None

        for r0 in range(0, n, chunk_rows):
            r1 = min(n, r0 + chunk_rows)
            blk_c = blocks[r0:r1]
            am_c = amax[r0:r1]
            nz_c = nonzero_blk[r0:r1]
            abs_c = blk_c.abs() if h_full_blk is None else None

            best_err = torch.full((r1 - r0, num_blocks), float("inf"), device=wf.device, dtype=torch.float32)
            best_sc = torch.zeros((r1 - r0, num_blocks), device=wf.device, dtype=torch.uint8)
            has_best = torch.zeros((r1 - r0, num_blocks), device=wf.device, dtype=torch.bool)

            for tau in taus:
                base_codes = encode_ue4m3(am_c / (float(tau) * sg_val))
                base_codes = torch.where(nz_c & (base_codes == 0), torch.ones_like(base_codes), base_codes)
                for delta in ulp_deltas:
                    cand_codes = nextafter_ue4m3(base_codes, int(delta))
                    cand_codes = torch.where(nz_c, cand_codes, torch.zeros_like(cand_codes))
                    cand_scales = decode_ue4m3(cand_codes, validate=False) * sg_val
                    safe_s = torch.where(cand_scales > 0.0, cand_scales, torch.ones_like(cand_scales)).unsqueeze(-1)
                    if h_full_blk is not None:
                        q_codes = quantize_e2m1_codes(blk_c / safe_s)
                        q_codes = torch.where(nz_c.unsqueeze(-1), q_codes, torch.zeros_like(q_codes))
                        w_hat = decode_e2m1_codes(q_codes) * cand_scales.unsqueeze(-1)
                        diff = blk_c - w_hat
                        hd = torch.einsum("nbi,bij->nbj", diff, h_full_blk)
                        err = (diff * hd).sum(dim=-1)
                    else:
                        assert abs_c is not None
                        q_mag = _quantize_e2m1_pos_values(abs_c / safe_s) * cand_scales.unsqueeze(-1)
                        diff = abs_c - q_mag
                        if h_diag_blk is not None:
                            err = (diff * diff * h_diag_blk).sum(dim=-1)
                        else:
                            err = (diff * diff).sum(dim=-1)

                    improved = (err < best_err) | (~has_best)
                    best_err = torch.where(improved, err, best_err)
                    best_sc = torch.where(improved, cand_codes, best_sc)
                    has_best = has_best | improved

            out_err[r0:r1] = best_err
            out_sc[r0:r1] = best_sc
            if need_codes and out_packed is not None:
                best_scales = decode_ue4m3(best_sc, validate=False) * sg_val
                safe_bs = torch.where(best_scales > 0.0, best_scales, torch.ones_like(best_scales)).unsqueeze(-1)
                qc_final = quantize_e2m1_codes(blk_c / safe_bs)
                qc_final = torch.where(nz_c.unsqueeze(-1), qc_final, torch.zeros_like(qc_final))
                out_packed[r0:r1] = pack_nibbles(qc_final.reshape(r1 - r0, k))

        return out_err, out_sc, out_packed

    max_w_val = float(amax.max().item())
    if rf is None and s_global is None and ct_divisor_snap and max_w_val > 0.0:
        snap_cands = [base_sg]
        for ue_lvl in (448.0, 384.0, 320.0):
            cand = max_w_val / (NVFP4_MAX_VAL * ue_lvl)
            if cand > 0.0 and math.isfinite(cand) and cand not in snap_cands:
                snap_cands.append(cand)
        best_total = float("inf")
        sg = base_sg
        for sg_cand in snap_cands:
            err_mat, _, _ = _solve_for_sg(sg_cand, need_codes=False)
            tot = float(err_mat.sum().item())
            if tot < best_total:
                best_total = tot
                sg = sg_cand
        _, best_scale_codes, w_packed = _solve_for_sg(sg, need_codes=True)
    elif rf is not None and s_global is None and max_w_val > 0.0:
        row_max = amax.amax(dim=-1)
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
        sg = base_sg
        for sg_cand in cand_sgs:
            if sg_cand <= 0.0 or not math.isfinite(sg_cand):
                continue
            err_mat, _, _ = _solve_for_sg(sg_cand, need_codes=False)
            total_obj = float((err_mat.sum(dim=-1) * rf).sum().item())
            if total_obj < best_total:
                best_total = total_obj
                sg = sg_cand
        _, best_scale_codes, w_packed = _solve_for_sg(sg, need_codes=True)
    else:
        sg = base_sg
        _, best_scale_codes, w_packed = _solve_for_sg(sg, need_codes=True)

    assert w_packed is not None
    return NVFP4Tensor(
        w_packed=w_packed.contiguous(),
        w_scales=best_scale_codes.contiguous(),
        s_global=sg,
        shape=(n, k),
        fusion_group=fusion_group,
    )


def _gpu_chunk_experts(dev: torch.device, e_cnt: int, n_out: int, k_in: int, elem_bytes: int) -> int:
    """Choose expert chunk size so single-transfer fits safely in free VRAM without OOM."""
    expert_bytes = max(1, n_out * k_in * elem_bytes)
    total_bytes = e_cnt * expert_bytes
    if dev.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            if free_b >= int(2.2 * total_bytes) + 256 * 1024 * 1024:
                return e_cnt
            budget = max(256 * 1024 * 1024, int(free_b * 0.35))
            return max(1, min(e_cnt, budget // expert_bytes))
        except Exception:
            pass
    if dev.type == "xpu":
        # Intel Arc Pro B70 / XPU: allow up to 1.5 GiB single transfer (covers 256x1024x2048 BF16 in 1 H2D!)
        target_b = 1536 * 1024 * 1024
        return max(1, min(e_cnt, target_b // expert_bytes))
    return min(e_cnt, 32)


def quantize_nvfp4_3d_moe(
    weight_3d: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
    s_global: Optional[float] = None,
    chunk_experts: Optional[int] = None,
) -> NVFP4Tensor:
    """Fast GPU-batched 3D packed MoE `[E, N, K]` NVFP4 quantizer (single shared s_global).

    Transfers BF16/FP16 directly to `device` (half PCIe traffic vs FP32), validates finiteness
    and computes shared `s_global` on GPU (no slow CPU scan over 500M+ elems), runs register-fused
    Triton ScaleSearch in VRAM-safe chunks, and writes directly into pre-allocated CPU output buffers.
    """
    if not isinstance(weight_3d, torch.Tensor):
        raise TypeError(f"weight_3d must be a torch.Tensor, got {type(weight_3d).__name__}")
    if weight_3d.numel() == 0:
        raise ValueError(f"weight_3d must be non-empty, got shape {tuple(weight_3d.shape)}")
    if weight_3d.ndim != 3:
        raise ValueError(f"Expected 3D MoE tensor [E, N, K], got {tuple(weight_3d.shape)}")
    e_cnt, n_out, k_in = int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2])
    assert_nested_group_geometry(k_in, group_size=16, superblock_size=32)

    dev = weight_3d.device if device is None else device
    total_rows = e_cnt * n_out
    w2d_src = weight_3d.detach().reshape(total_rows, k_in)

    if chunk_experts is None:
        chunk_e = _gpu_chunk_experts(dev, e_cnt, n_out, k_in, w2d_src.element_size())
    else:
        chunk_e = max(1, min(e_cnt, int(chunk_experts)))

    # Fast single-transfer path when entire 3D weight fits safely in VRAM (1 H2D, 0 CPU scan!)
    if chunk_e == e_cnt and dev.type in ("cuda", "xpu"):
        w_dev = w2d_src.to(device=dev)
        assert_finite_weight(w_dev, "weight_3d")
        if s_global is None:
            max_abs = float(w_dev.abs().amax().item())
            sg = 1.0 if max_abs == 0.0 else float(max_abs / (NVFP4_MAX_VAL * UE4M3_MAX_VAL))
        else:
            sg = float(s_global)
        qt = quantize_nvfp4(w_dev, s_global=sg, fusion_group=0, ct_divisor_snap=False, _skip_finite_check=True)
        out_p = qt.w_packed.to("cpu").contiguous()
        out_s = qt.w_scales.to("cpu").contiguous()
        del w_dev, qt
        return NVFP4Tensor(
            w_packed=out_p,
            w_scales=out_s,
            s_global=sg,
            shape=(total_rows, k_in),
            fusion_group=0,
        )

    # Multi-chunk VRAM-bounded path with pre-allocated CPU buffers (zero torch.cat copy!)
    if s_global is None:
        max_abs = 0.0
        if dev.type in ("cuda", "xpu"):
            for e0 in range(0, e_cnt, chunk_e):
                e1 = min(e_cnt, e0 + chunk_e)
                wc_dev = weight_3d[e0:e1].to(device=dev)
                assert_finite_weight(wc_dev, "weight_3d")
                v = float(wc_dev.abs().amax().item())
                if v > max_abs:
                    max_abs = v
                del wc_dev
        else:
            assert_finite_weight(w2d_src, "weight_3d")
            max_abs = float(w2d_src.abs().amax().item())
        sg = 1.0 if max_abs == 0.0 else float(max_abs / (NVFP4_MAX_VAL * UE4M3_MAX_VAL))
    else:
        sg = float(s_global)
        if dev.type == "cpu":
            assert_finite_weight(w2d_src, "weight_3d")

    already_checked = (s_global is None) or (dev.type == "cpu")
    w_p_all = torch.empty((total_rows, k_in // 2), dtype=torch.uint8)
    w_s_all = torch.empty((total_rows, k_in // 16), dtype=torch.uint8)
    for e0 in range(0, e_cnt, chunk_e):
        e1 = min(e_cnt, e0 + chunk_e)
        r0 = e0 * n_out
        r1 = e1 * n_out
        wc = w2d_src[r0:r1].to(device=dev)
        if not already_checked:
            assert_finite_weight(wc, "weight_3d")
        qc = quantize_nvfp4(wc, s_global=sg, fusion_group=0, ct_divisor_snap=False, _skip_finite_check=True)
        w_p_all[r0:r1].copy_(qc.w_packed.to("cpu"))
        w_s_all[r0:r1].copy_(qc.w_scales.to("cpu"))
        del wc, qc

    return NVFP4Tensor(
        w_packed=w_p_all,
        w_scales=w_s_all,
        s_global=sg,
        shape=(total_rows, k_in),
        fusion_group=0,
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

    if hessian_diag is not None:
        assert_finite_weight(hessian_diag, "hessian_diag")
        if hessian_diag.shape != (k,):
            raise ValueError(f"hessian_diag must have shape ({k},), got {tuple(hessian_diag.shape)}")

    # Fused Triton register-resident path (CUDA + Intel XPU)
    use_triton = (
        tuple(round(float(a), 6) for a in clip_alphas) == (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)
        and weight.device.type in ("cuda", "xpu")
    )
    if use_triton:
        from .quant_triton import quant_triton_available, triton_quantize_int4_uint4b8

        if quant_triton_available(weight.device):
            h_dev = (
                hessian_diag.to(device=weight.device, dtype=torch.float32).clamp(min=0.0)
                if hessian_diag is not None
                else None
            )
            w_packed, best_scales = triton_quantize_int4_uint4b8(
                weight.detach().contiguous(), group_size=group_size, hessian_diag=h_dev
            )
            return INT4Uint4b8Tensor(
                w_packed=w_packed.contiguous(),
                w_scales=best_scales.contiguous(),
                shape=(n, k),
                group_size=group_size,
                fusion_group=fusion_group,
            )

    wf = weight.to(torch.float32)
    num_groups = k // group_size
    blocks = wf.reshape(n, num_groups, group_size)

    h_diag_blk: Optional[torch.Tensor] = None
    if hessian_diag is not None:
        h_diag_blk = hessian_diag.to(device=wf.device, dtype=torch.float32).clamp(min=0.0).reshape(1, num_groups, group_size)

    fp16_min_pos = float(torch.finfo(torch.float16).tiny)
    fp16_max = float(torch.finfo(torch.float16).max)
    chunk_rows = max(1, min(n, max(1, 16_777_216 // max(1, k))))

    w_packed = torch.empty((n, k // 2), device=wf.device, dtype=torch.uint8)
    best_scales_all = torch.empty((n, num_groups), device=wf.device, dtype=torch.float16)

    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        blk_c = blocks[r0:r1]
        amax_c = blk_c.abs().amax(dim=-1)
        nz_c = amax_c > 0.0

        best_err = torch.full((r1 - r0, num_groups), float("inf"), device=wf.device, dtype=torch.float32)
        best_scales = torch.zeros((r1 - r0, num_groups), device=wf.device, dtype=torch.float16)
        has_best = torch.zeros((r1 - r0, num_groups), device=wf.device, dtype=torch.bool)

        for alpha in clip_alphas:
            s_fp32 = (amax_c * float(alpha) / 7.0).clamp(min=0.0, max=fp16_max)
            s_fp16 = s_fp32.to(torch.float16)
            s_f = s_fp16.to(torch.float32)
            s_f = torch.where(nz_c & (s_f == 0.0), torch.full_like(s_f, fp16_min_pos), s_f)
            s_fp16 = s_f.to(torch.float16)

            safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f)).unsqueeze(-1)
            q_signed = torch.round(blk_c / safe_s).clamp(-8, 7)
            q_signed = torch.where(nz_c.unsqueeze(-1), q_signed, torch.zeros_like(q_signed))
            diff = blk_c - q_signed * s_f.unsqueeze(-1)
            if h_diag_blk is not None:
                err = (diff * diff * h_diag_blk).sum(dim=-1)
            else:
                err = (diff * diff).sum(dim=-1)

            improved = (err < best_err) | (~has_best)
            best_err = torch.where(improved, err, best_err)
            best_scales = torch.where(improved, s_fp16, best_scales)
            has_best = has_best | improved

        best_scales_all[r0:r1] = best_scales
        bs_f = best_scales.to(torch.float32)
        safe_bs = torch.where(bs_f > 0.0, bs_f, torch.ones_like(bs_f)).unsqueeze(-1)
        q_final = torch.round(blk_c / safe_bs).clamp(-8, 7)
        q_final = torch.where(nz_c.unsqueeze(-1), q_final, torch.zeros_like(q_final))
        w_packed[r0:r1] = pack_nibbles((q_final + 8).to(torch.uint8).reshape(r1 - r0, k))

    return INT4Uint4b8Tensor(
        w_packed=w_packed.contiguous(),
        w_scales=best_scales_all.contiguous(),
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
