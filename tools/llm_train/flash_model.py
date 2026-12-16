"""
Flash an exported `.tllm` quantized model directly into the ESP32-S3 `llm_weights`
partition (offset 0x4F0000 in partitions.csv).

Usage:
  python flash_model.py --port COM5 --model build/model_11m_q4.tllm
"""

import argparse
import subprocess
import sys
from pathlib import Path

LLM_PARTITION_OFFSET = "0x4F0000"
LLM_PARTITION_MAX_BYTES = 0xAE0000  # 10.875 MB


def main() -> None:
    parser = argparse.ArgumentParser(description="Flash .tllm model to ESP32-S3 llm_weights partition.")
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM5 or /dev/ttyACM0)")
    parser.add_argument("--baud", default="921600")
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    size = args.model.stat().st_size
    if size > LLM_PARTITION_MAX_BYTES:
        sys.exit(f"ERROR: {args.model} ({size} B) exceeds llm_weights partition ({LLM_PARTITION_MAX_BYTES} B).")

    cmd = [
        sys.executable, "-m", "esptool",
        "--chip", "esp32s3",
        "--port", args.port,
        "--baud", str(args.baud),
        "write_flash",
        LLM_PARTITION_OFFSET,
        str(args.model),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
