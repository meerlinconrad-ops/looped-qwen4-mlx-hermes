#!/usr/bin/env python3
"""Download SHA-256 verified Looped-Qwen4 sidecars and apply MLX `qwen4_exp` patch.

Usage:
  /path/to/mlx-venv/bin/python mlx_integration/install_patch.py \
      --sidecar-dir ~/models/Looped-Qwen4-35B-A3B-Sidecar
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import time
from pathlib import Path

TITUS_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
TITUS_REV = "7b08957d6bf36562a825e3c248285c37f6c361b6"
TITUS_SHAS = {
    "mlx/default_t2": "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee",
    "mlx/default_t3": "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a",
}
COLD_REPO = "jayyun98/Looped-Qwen4-35B-A3B-MLX"
COLD_SHA = "81d4efc1ccb19b3ae0a81e90e5505fb15d9c0daec1ee3c028dd3942cf7354b42"


def download_sidecars(dst: Path) -> None:
    from huggingface_hub import hf_hub_download

    dst.mkdir(parents=True, exist_ok=True)
    for sub, expected in TITUS_SHAS.items():
        (dst / sub).mkdir(parents=True, exist_ok=True)
        for fn in ("loop_adapter_mlx.safetensors", "loop_adapter_mlx.json"):
            src = hf_hub_download(TITUS_REPO, f"{sub}/{fn}", revision=TITUS_REV)
            shutil.copyfile(src, dst / sub / fn)
        actual = hashlib.sha256((dst / sub / "loop_adapter_mlx.safetensors").read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {sub}: {actual} != {expected}")
        print(f"[OK] Verified {sub} ({actual[:16]}...)")

    (dst / "cold_t2").mkdir(parents=True, exist_ok=True)
    cold_src = hf_hub_download(COLD_REPO, "adapter.safetensors")
    cold_dst = dst / "cold_t2" / "adapter.safetensors"
    shutil.copyfile(cold_src, cold_dst)
    actual_cold = hashlib.sha256(cold_dst.read_bytes()).hexdigest()
    if actual_cold != COLD_SHA:
        raise ValueError(f"SHA-256 mismatch for cold_t2: {actual_cold} != {COLD_SHA}")
    print(f"[OK] Verified cold_t2 ({actual_cold[:16]}...)")


def install_mlx_vlm_patch() -> None:
    import mlx_vlm.models.qwen4_exp as qwen4_exp_pkg

    pkg_dir = Path(qwen4_exp_pkg.__file__).resolve().parent
    site_packages = pkg_dir.parent.parent.parent
    here = Path(__file__).resolve().parent

    shutil.copyfile(here / "looped_qwen4.py", pkg_dir / "looped_qwen4.py")
    print(f"[OK] Installed {pkg_dir / 'looped_qwen4.py'}")

    shutil.copyfile(here / "fast_kernels.py", pkg_dir / "fast_kernels.py")
    print(f"[OK] Installed {pkg_dir / 'fast_kernels.py'}")

    lang_py = pkg_dir / "language.py"
    if "fast_kernels" in lang_py.read_text(encoding="utf-8"):
        print(f"[OK] {lang_py} already patched — skipping language patch.")
    else:
        if "get_qwen4_loop_runtime" in lang_py.read_text(encoding="utf-8"):
            raise RuntimeError(
                f"{lang_py} has the old loop-only patch. Reinstall mlx-vlm==0.8.3 "
                "before applying the full Phase-2 patch (pristine base required)."
            )
        bak = lang_py.with_suffix(f".py.bak-{int(time.time())}")
        shutil.copy2(lang_py, bak)
        print(f"[BACKUP] Saved backup to {bak}")

        patch_file = here / "qwen4_exp_language.patch"
        subprocess.run(
            ["patch", "-p1", "-d", str(site_packages), "-i", str(patch_file)],
            check=True,
        )
        print(f"[OK] Applied full Looped-Qwen4 + MTP + APC + Fused-Kernel patch to {lang_py}")

    # APC Failsafe in mlx_vlm/generate/ar.py (cold-prefill fallback + prefix-aware admission)
    ar_py = site_packages / "mlx_vlm/generate/ar.py"
    if "falling back to uncached cold prefill" in ar_py.read_text(encoding="utf-8"):
        print(f"[OK] {ar_py} already patched — skipping APC failsafe patch.")
        return
    ar_bak = ar_py.with_suffix(f".py.bak-{int(time.time())}")
    shutil.copy2(ar_py, ar_bak)
    print(f"[BACKUP] Saved backup to {ar_bak}")
    subprocess.run(
        ["patch", "-p1", "-d", str(site_packages), "-i", str(here / "ar_apc_failsafe.patch")],
        check=True,
    )
    print(f"[OK] Applied APC failsafe patch to {ar_py}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sidecar-dir", type=Path, default=Path.home() / "models" / "Looped-Qwen4-35B-A3B-Sidecar")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-patch", action="store_true")
    args = ap.parse_args()

    if not args.skip_download:
        download_sidecars(args.sidecar_dir.expanduser())
    if not args.skip_patch:
        install_mlx_vlm_patch()


if __name__ == "__main__":
    main()
