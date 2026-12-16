"""
Flash an exported `.vmod` INT8 streaming ASR model directly into the ESP32-S3
`voice_models` partition (offset 0x310000 in partitions.csv).

Usage:
  python flash_voice_models.py --port COM5 --model build/asr_int8.vmod
"""

import argparse
import subprocess
import sys
from pathlib import Path

VOICE_PARTITION_OFFSET = "0x310000"
VOICE_PARTITION_MAX_BYTES = 0x1E0000  # 1.875 MB


def main() -> None:
    parser = argparse.ArgumentParser(description="Flash .vmod ASR binary to ESP32-S3 voice_models partition.")
    parser.add_argument("--port", required=True)
    parser.add_argument("--baud", default="921600")
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    size = args.model.stat().st_size
    if size > VOICE_PARTITION_MAX_BYTES:
        sys.exit(f"ERROR: {args.model} ({size} B) exceeds voice_models partition ({VOICE_PARTITION_MAX_BYTES} B).")

    cmd = [
        sys.executable, "-m", "esptool",
        "--chip", "esp32s3",
        "--port", args.port,
        "--baud", str(args.baud),
        "write_flash",
        VOICE_PARTITION_OFFSET,
        str(args.model),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
