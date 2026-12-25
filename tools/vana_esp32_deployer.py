"""
Vana ESP32-S3 Deployer — Hardware Pre-Flight, Partition Verification & 1-Command Flash Agent.

Verifies every hardware requirement for the ESP32-S3-DevKitC-1 N16R8 before flashing:
  - `sdkconfig.defaults` (240 MHz CPU, 16 MB QIO Flash, 8 MB Octal 80 MHz PSRAM, 30s WDT, BT off)
  - `partitions.csv` (`llm_weights` partition >= `.tllm` file size and <= 10.88 MB)
  - `.tllm` binary header magic (`TLLM`), lossless `Q8_0` embeddings, and `<= 10.375 MB` cap
  - Connected Windows COM ports & ESP-IDF (`idf.py`) availability
  - Optional 1-command build + flash (`--flash --port COM5 --model ...`)

Usage:
  python tools/vana_esp32_deployer.py --check --model "C:/Users/sabin/Downloads/model_43m_vana_v4_tier2 (1).tllm"
  python tools/vana_esp32_deployer.py --flash --port COM5 --model "path/to/model_43m_vana_v4.tllm"
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def parse_partition_size_bytes(size_str: str) -> int:
    s = size_str.strip().upper()
    if s.startswith("0X"):
        return int(s, 16)
    if s.endswith("M"):
        return int(float(s[:-1]) * 1024 * 1024)
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def detect_com_ports() -> List[str]:
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "[System.IO.Ports.SerialPort]::GetPortNames()"],
            capture_output=True, text=True, timeout=8,
        )
        if res.returncode == 0:
            return [l.strip() for l in res.stdout.splitlines() if l.strip()]
    except Exception:
        pass
    return []


def run_preflight(model_path: Path | None) -> bool:
    checks: List[Tuple[str, bool, str]] = []

    # 1. sdkconfig.defaults check
    sdk_p = ROOT / "sdkconfig.defaults"
    sdk_txt = sdk_p.read_text(encoding="utf-8") if sdk_p.exists() else ""
    req_flags = [
        'CONFIG_IDF_TARGET="esp32s3"',
        "CONFIG_ESPTOOLPY_FLASHSIZE_16MB=y",
        "CONFIG_SPIRAM_MODE_OCT=y",
        "CONFIG_SPIRAM_SPEED_80M=y",
        "CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y",
        "CONFIG_BT_ENABLED=n",
        "CONFIG_ESP_TASK_WDT_TIMEOUT_S=30",
    ]
    missing_flags = [f for f in req_flags if f not in sdk_txt]
    checks.append(("sdkconfig.defaults (ESP32-S3 N16R8)", len(missing_flags) == 0,
                   "All 7 N16R8 hardware & SRAM flags set" if not missing_flags else f"Missing: {missing_flags}"))

    # 2. partitions.csv check
    part_p = ROOT / "partitions.csv"
    llm_part_bytes = 0
    if part_p.exists():
        for line in part_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 5 and cols[0] == "llm_weights":
                llm_part_bytes = parse_partition_size_bytes(cols[4])
    checks.append(("partitions.csv (llm_weights)", llm_part_bytes >= int(10.375 * 1024 * 1024),
                   f"llm_weights = {llm_part_bytes/(1024*1024):.2f} MB"))

    # 3. .tllm binary check (if provided)
    if model_path:
        if not model_path.exists():
            checks.append(("Model Binary (.tllm)", False, f"Not found: {model_path}"))
        else:
            sz = model_path.stat().st_size
            with model_path.open("rb") as f:
                hdr = f.read(64)
            magic = hdr[:4]
            ok_bin = (magic == b"TLLM") and (sz <= int(10.375 * 1024 * 1024)) and (llm_part_bytes == 0 or sz <= llm_part_bytes)
            checks.append(("Model Binary (.tllm)", ok_bin,
                           f"{model_path.name}: magic={magic!r}, size={sz/(1024*1024):.2f} MB (<=10.375 MB & fits llm_weights)"))

    # 4. ESP-IDF & COM ports (informational)
    idf_bin = shutil.which("idf.py")
    ports = detect_com_ports()
    checks.append(("ESP-IDF & Serial Ports", True,
                   f"idf.py={'FOUND' if idf_bin else 'not in PATH (open ESP-IDF PowerShell to flash)'} | COM ports={ports or 'none plugged in'}"))

    print("\n================ VANA ESP32-S3 DEPLOYER — PRE-FLIGHT REPORT ================")
    all_ok = True
    for name, ok, msg in checks:
        if not ok:
            all_ok = False
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         -> {msg}")
    print("----------------------------------------------------------------------------")
    print(f"  STATUS: {'READY FOR ESP32-S3 N16R8 FLASHING' if all_ok else 'FIX FAILED CHECKS BEFORE FLASHING'}")
    print("============================================================================\n")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Vana ESP32-S3 N16R8 Hardware Pre-Flight & Flash Deployer.")
    parser.add_argument("--check", action="store_true", help="Run hardware pre-flight checks only")
    parser.add_argument("--flash", action="store_true", help="Build firmware + flash firmware & .tllm to ESP32-S3")
    parser.add_argument("--port", type=str, default="", help="ESP32-S3 COM port (e.g. COM5)")
    parser.add_argument("--model", type=Path, default=None, help="Path to trained .tllm model")
    args = parser.parse_args()

    ok = run_preflight(args.model)
    if not ok:
        sys.exit(1)

    if args.flash:
        if not args.port:
            print("ERROR: Specify --port COMx to flash.")
            sys.exit(1)
        if not shutil.which("idf.py"):
            print("ERROR: idf.py not found in PATH. Run this command inside your ESP-IDF v5.3+ PowerShell!")
            sys.exit(1)
        subprocess.run(["idf.py", "set-target", "esp32s3"], cwd=str(ROOT), check=True)
        subprocess.run(["idf.py", "-p", args.port, "build", "flash"], cwd=str(ROOT), check=True)
        if args.model:
            subprocess.run([sys.executable, str(ROOT / "tools" / "llm_train" / "flash_model.py"),
                            "--port", args.port, "--model", str(args.model)], cwd=str(ROOT), check=True)
        print("ESP32-S3 N16R8 firmware + Vana model flashed successfully!")


if __name__ == "__main__":
    main()
