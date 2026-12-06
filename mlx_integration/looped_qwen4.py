"""Native MLX recurrent-depth sidecar runtime for Qwen4-35B-A3B (`qwen4_exp` / `qwen4_moe`).

Supports:
- `off` / `stock` / `t1`: Unmodified single-pass Qwen4 (`T=1`, 40 cache entries).
- `titus_t2`: Jason Titus `Looped-Qwen4-35B-A3B` (`mlx/default_t2`, `T=2`, 56 cache entries).
- `cold_t2`: `jayyun98/Looped-Qwen4-35B-A3B-MLX` Cold `T=2` overlay (`T=2`, 56 cache entries).
- `titus_t3`: Jason Titus `Looped-Qwen4-35B-A3B` (`mlx/default_t3`, `T=3`, 72 cache entries).
- `titus_t3_cd`: `titus_t3` + inference-time `LoopCD-Hidden` (`omega=0.15`, `ref="first"`).

Controlled via environment variables:
- `QWEN4_LOOP_MODE`: `off` | `titus_t2` | `cold_t2` | `titus_t3` | `titus_t3_cd` (default: `off`)
- `QWEN4_LOOP_CD_OMEGA`: optional float override for `LoopCD` omega
- `QWEN4_LOOP_SIDECAR_DIR`: local directory holding verified sidecar weights
  (default: `~/models/Looped-Qwen4-35B-A3B-Sidecar`)
- `QWEN4_LOOP_RUNTIME_FILE`: optional JSON file (`{"mode": ..., "omega": ...}`) for
  zero-reload switching across same-pass-count modes when `APC_ENABLED=0`.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import mlx.core as mx

logger = logging.getLogger(__name__)

DEFAULT_SIDECAR_DIR = Path.home() / "models" / "Looped-Qwen4-35B-A3B-Sidecar"
EPS = 1e-6


@mx.compile
def _compiled_titus_entry_rms_match(
    anchor: mx.array,
    s_prev: mx.array,
    norm_s_w: mx.array,
    norm_a_w: mx.array,
    entry_a_t: mx.array,
    entry_b_t: mx.array,
    gs_tanh: mx.array,
    gm_eff: mx.array,
) -> mx.array:
    orig_dtype = anchor.dtype
    prefix = anchor.shape[:-1]
    af = anchor.astype(mx.float32).reshape(*prefix, 4, 2048)
    sf = s_prev.astype(mx.float32).reshape(*prefix, 4, 2048)

    inv_rms_s = mx.rsqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + EPS)
    ns = sf * inv_rms_s * (1.0 + norm_s_w)

    af_ms = mx.mean(af * af, axis=-1, keepdims=True)
    inv_rms_a = mx.rsqrt(af_ms + EPS)
    r_rms_a = mx.sqrt(af_ms + EPS)
    na = af * inv_rms_a * (1.0 + norm_a_w)

    ns_rms = mx.sqrt(mx.mean(ns * ns, axis=-1, keepdims=True) + EPS)
    s_hat = ns * (r_rms_a / ns_rms)

    cat_in = mx.concatenate(
        [ns.reshape(*prefix, 8192), na.reshape(*prefix, 8192)], axis=-1
    ).astype(entry_a_t.dtype)
    delta4 = (
        ((cat_in @ entry_a_t) @ entry_b_t)
        .astype(mx.float32)
        .reshape(*prefix, 4, 2048)
    )
    d_rms = mx.sqrt(mx.mean(delta4 * delta4, axis=-1, keepdims=True) + EPS)
    delta4 = delta4 * (r_rms_a / d_rms)

    out4 = af + gs_tanh * (s_hat - af) + gm_eff * delta4
    return out4.reshape(*prefix, 8192).astype(orig_dtype)


@mx.compile
def _compiled_titus_mixer_rms_match(
    h_cur: mx.array,
    m_source: mx.array,
    norm_w: mx.array,
    mix_a_t: mx.array,
    mix_b_t: mx.array,
    one_plus_dk_eff: mx.array,
    gamma_eff: mx.array,
) -> mx.array:
    orig_dtype = h_cur.dtype
    prefix = h_cur.shape[:-1]
    m4 = m_source.astype(mx.float32).reshape(*prefix, 4, 2048)
    inv_rms_m = mx.rsqrt(mx.mean(m4 * m4, axis=-1, keepdims=True) + EPS)
    u_flat = (m4 * inv_rms_m * (1.0 + norm_w)).reshape(*prefix, 8192)

    delta4 = (
        ((u_flat.astype(mix_a_t.dtype) @ mix_a_t) @ mix_b_t)
        .astype(mx.float32)
        .reshape(*prefix, 4, 2048)
    )
    x4 = h_cur.astype(mx.float32).reshape(*prefix, 4, 2048)
    x_rms = mx.sqrt(mx.mean(x4 * x4, axis=-1, keepdims=True) + EPS)
    d_rms = mx.sqrt(mx.mean(delta4 * delta4, axis=-1, keepdims=True) + EPS)
    delta4 = delta4 * (x_rms / d_rms)

    out4 = one_plus_dk_eff * x4 + gamma_eff * delta4
    return out4.reshape(*prefix, 8192).astype(orig_dtype)


@mx.compile
def _compiled_cold_entry(
    anchor: mx.array,
    s_prev: mx.array,
    tanh_state_gate: mx.array,
) -> mx.array:
    orig_dtype = anchor.dtype
    prefix = anchor.shape[:-1]
    xf = anchor.astype(mx.float32).reshape(*prefix, 4, 2048)
    pf = s_prev.astype(mx.float32).reshape(*prefix, 4, 2048)
    scale = mx.sqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    p_rms = mx.sqrt(mx.mean(pf * pf, axis=-1, keepdims=True) + EPS)
    carry = (pf / p_rms) * scale - xf
    out4 = xf + tanh_state_gate * carry
    return out4.reshape(*prefix, 8192).astype(orig_dtype)


@mx.compile
def _compiled_loop_cd_per_stream(
    s_final: mx.array, s_ref: mx.array, omega: float
) -> mx.array:
    orig_dtype = s_final.dtype
    prefix = s_final.shape[:-1]
    mf4 = s_final.astype(mx.float32).reshape(*prefix, 4, 2048)
    rf4 = s_ref.astype(mx.float32).reshape(*prefix, 4, 2048)
    cand = mf4 + omega * (mf4 - rf4)
    m_rms = mx.sqrt(mx.mean(mf4 * mf4, axis=-1, keepdims=True) + EPS)
    c_rms = mx.sqrt(mx.mean(cand * cand, axis=-1, keepdims=True) + EPS)
    ext4 = cand * (m_rms / c_rms)
    return ext4.reshape(*prefix, 8192).astype(orig_dtype)


class Qwen4LoopRuntime:
    """Pre-loaded, compiled recurrent-depth adapter for Qwen4-35B-A3B (`4 x 2048`)."""

    def __init__(
        self,
        mode: str,
        num_passes: int,
        core_start: int = 12,
        core_end: int = 28,
        hc_count: int = 4,
        hidden_size: int = 2048,
        weights: Optional[Dict[str, mx.array]] = None,
        meta: Optional[Dict[str, Any]] = None,
        loop_cd_omega: float = 0.0,
    ) -> None:
        self.mode = mode
        self.num_passes = num_passes
        self.core_start = core_start
        self.core_end = core_end
        self.core_span = core_end - core_start
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.weights = weights or {}
        self.meta = meta or {}
        self.loop_cd_omega = float(loop_cd_omega)
        self.mixer_layers = (
            set(int(x) for x in self.meta.get("mixer_layers", (15, 19, 23, 27)))
            if mode.startswith("titus_")
            else set()
        )
        self.loop_cd_ref = str(self.meta.get("loop_cd_ref", "first"))

        self._entry_gates: Dict[int, tuple[mx.array, mx.array]] = {}
        self._mixer_gates: Dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
        self._cold_tanh_gate: Optional[mx.array] = None

        if mode.startswith("titus_") and num_passes > 1:
            w = self.weights
            self._norm_s = w["workspace_entry.norm_s.weight"].astype(mx.float32)
            self._norm_a = w["workspace_entry.norm_a.weight"].astype(mx.float32)
            self._entry_a_t = w["workspace_entry.entry_a_t"]
            self._entry_b_t = w["workspace_entry.entry_b_t"]
            self._mixer_shared: Dict[int, tuple[mx.array, mx.array, mx.array]] = {}
            for lid in self.mixer_layers:
                self._mixer_shared[lid] = (
                    w[f"mixer.{lid}.norm.weight"].astype(mx.float32),
                    w[f"mixer.{lid}.mix_a_t"],
                    w[f"mixer.{lid}.mix_b_t"],
                )
            for p in range(1, num_passes):
                gs_tanh = w[f"pass.{p}.workspace_entry.gs_tanh"].astype(mx.float32)
                gm_raw = w[f"pass.{p}.workspace_entry.gm"].astype(mx.float32)
                gm_eff = (
                    mx.tanh(gm_raw)
                    if self.meta.get("delta_rms_match", True)
                    else gm_raw
                )
                self._entry_gates[p] = (gs_tanh, gm_eff)
                for lid in self.mixer_layers:
                    dk_raw = w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"].astype(
                        mx.float32
                    )
                    ga_raw = w[f"pass.{p}.mixer.{lid}.gamma"].astype(mx.float32)
                    if self.meta.get("delta_rms_match", True):
                        dk_eff = 1.0 + mx.tanh(dk_raw - 1.0)
                        ga_eff = mx.tanh(ga_raw)
                    else:
                        dk_eff = dk_raw
                        ga_eff = ga_raw
                    self._mixer_gates[(p, lid)] = (dk_eff, ga_eff)
            mx.eval(
                self._norm_s,
                self._norm_a,
                *[t for pair in self._entry_gates.values() for t in pair],
                *[t for pair in self._mixer_gates.values() for t in pair],
            )
        elif mode == "cold_t2":
            sg = self.weights["entry.state_gate"].astype(mx.float32)
            self._cold_tanh_gate = mx.tanh(sg)
            mx.eval(self._cold_tanh_gate)

    def apply_workspace_entry(
        self, pass_idx: int, anchor: mx.array, s_prev: mx.array
    ) -> mx.array:
        if self.mode == "cold_t2":
            return _compiled_cold_entry(anchor, s_prev, self._cold_tanh_gate)
        gs_tanh, gm_eff = self._entry_gates[pass_idx]
        return _compiled_titus_entry_rms_match(
            anchor,
            s_prev,
            self._norm_s,
            self._norm_a,
            self._entry_a_t,
            self._entry_b_t,
            gs_tanh,
            gm_eff,
        )

    def apply_mixer(
        self, pass_idx: int, layer_idx: int, h_cur: mx.array, m_source: mx.array
    ) -> mx.array:
        if layer_idx not in self.mixer_layers:
            return h_cur
        norm_w, mix_a_t, mix_b_t = self._mixer_shared[layer_idx]
        dk_eff, ga_eff = self._mixer_gates[(pass_idx, layer_idx)]
        return _compiled_titus_mixer_rms_match(
            h_cur, m_source, norm_w, mix_a_t, mix_b_t, dk_eff, ga_eff
        )

    def apply_loop_cd(
        self, s_final: mx.array, s_first: mx.array, s_penultimate: Optional[mx.array] = None
    ) -> mx.array:
        if self.loop_cd_omega == 0.0 or self.num_passes < 2:
            return s_final
        s_ref = (
            s_first
            if self.loop_cd_ref == "first" or s_penultimate is None
            else s_penultimate
        )
        return _compiled_loop_cd_per_stream(s_final, s_ref, self.loop_cd_omega)


def _normalize_mode(raw_mode: str) -> str:
    m = (raw_mode or "off").strip().lower().replace("-", "_")
    aliases = {
        "": "off",
        "0": "off",
        "false": "off",
        "none": "off",
        "stock": "off",
        "t1": "off",
        "t2": "titus_t2",
        "default_t2": "titus_t2",
        "t3": "titus_t3",
        "default_t3": "titus_t3",
        "t3_cd": "titus_t3_cd",
        "titus_t3_loopcd": "titus_t3_cd",
    }
    return aliases.get(m, m)


@lru_cache(maxsize=8)
def _load_loop_runtime_cached(
    mode: str, omega_override: Optional[float], sidecar_dir_str: str
) -> Optional[Qwen4LoopRuntime]:
    if mode == "off":
        return None
    sidecar_dir = Path(sidecar_dir_str).expanduser()
    if mode in ("titus_t2", "titus_t3", "titus_t3_cd"):
        sub = "mlx/default_t2" if mode == "titus_t2" else "mlx/default_t3"
        st_path = sidecar_dir / sub / "loop_adapter_mlx.safetensors"
        js_path = sidecar_dir / sub / "loop_adapter_mlx.json"
        if not st_path.is_file() or not js_path.is_file():
            raise FileNotFoundError(
                f"Looped-Qwen4 sidecar missing at {st_path}; run `python mlx_integration/install_patch.py`"
            )
        meta = json.loads(js_path.read_text(encoding="utf-8"))
        weights = mx.load(str(st_path))
        default_omega = 0.15 if mode == "titus_t3_cd" else float(meta.get("loop_cd_omega", 0.0))
        omega = default_omega if omega_override is None else float(omega_override)
        rt = Qwen4LoopRuntime(
            mode=mode,
            num_passes=int(meta["num_passes"]),
            core_start=int(meta.get("core_start", 12)),
            core_end=int(meta.get("core_end", 28)),
            hc_count=int(meta.get("hc_count", 4)),
            hidden_size=int(meta.get("hidden_size", 2048)),
            weights=weights,
            meta=meta,
            loop_cd_omega=omega,
        )
        logger.info(
            "Loaded Looped-Qwen4 runtime mode=%s passes=%d span=[%d..%d) cd_omega=%.3f",
            mode,
            rt.num_passes,
            rt.core_start,
            rt.core_end,
            rt.loop_cd_omega,
        )
        return rt
    if mode == "cold_t2":
        st_path = sidecar_dir / "cold_t2" / "adapter.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Cold T2 sidecar missing at {st_path}")
        weights = mx.load(str(st_path))
        omega = 0.0 if omega_override is None else float(omega_override)
        rt = Qwen4LoopRuntime(
            mode="cold_t2",
            num_passes=2,
            core_start=12,
            core_end=28,
            hc_count=4,
            hidden_size=2048,
            weights=weights,
            meta={"loop_cd_ref": "first"},
            loop_cd_omega=omega,
        )
        logger.info("Loaded Looped-Qwen4 runtime mode=cold_t2 passes=2 span=[12..28)")
        return rt
    raise ValueError(f"Unsupported QWEN4_LOOP_MODE: {mode!r}")


_RUNTIME_FILE_CACHE: tuple[Optional[str], int, str, Optional[float]] = (
    None,
    -1,
    "off",
    None,
)


def _resolve_mode_and_omega() -> tuple[str, Optional[float]]:
    global _RUNTIME_FILE_CACHE
    rt_file = os.environ.get("QWEN4_LOOP_RUNTIME_FILE", "").strip()
    if rt_file:
        try:
            st = os.stat(rt_file)
            if _RUNTIME_FILE_CACHE[0] == rt_file and _RUNTIME_FILE_CACHE[1] == st.st_mtime_ns:
                return _RUNTIME_FILE_CACHE[2], _RUNTIME_FILE_CACHE[3]
            data = json.loads(Path(rt_file).read_text(encoding="utf-8"))
            mode = _normalize_mode(str(data.get("mode", "off")))
            raw_om = data.get("omega", None)
            omega = None if raw_om is None else float(raw_om)
            _RUNTIME_FILE_CACHE = (rt_file, st.st_mtime_ns, mode, omega)
            return mode, omega
        except FileNotFoundError:
            pass
    mode = _normalize_mode(os.environ.get("QWEN4_LOOP_MODE", "off"))
    raw_om = os.environ.get("QWEN4_LOOP_CD_OMEGA", "").strip()
    omega = float(raw_om) if raw_om else None
    return mode, omega


def get_qwen4_loop_runtime(args: Any = None) -> Optional[Qwen4LoopRuntime]:
    """Return active `Qwen4LoopRuntime` if enabled and compatible with 40-layer 4x2048 Qwen4-35B-A3B."""
    if args is not None:
        if (
            getattr(args, "num_hidden_layers", None) != 40
            or getattr(args, "hc_count", None) != 4
            or getattr(args, "hidden_size", None) != 2048
        ):
            return None
    mode, omega = _resolve_mode_and_omega()
    if mode == "off":
        return None
    sidecar_dir = os.environ.get("QWEN4_LOOP_SIDECAR_DIR", str(DEFAULT_SIDECAR_DIR))
    return _load_loop_runtime_cached(mode, omega, sidecar_dir)


def loop_cache_to_layer_idx(
    cache_idx: int, num_layers: int, loop_rt: Optional[Qwen4LoopRuntime]
) -> int:
    """Map any cache index (`0 .. 40 + 16*(T-1) - 1`) back to its physical `self.layers` index."""
    if cache_idx < num_layers or loop_rt is None or loop_rt.num_passes <= 1:
        return cache_idx
    extra = cache_idx - num_layers
    return loop_rt.core_start + (extra % loop_rt.core_span)
