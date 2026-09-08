from __future__ import annotations

import subprocess

import torch


def main() -> None:
    print(f"torch.__version__: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU 0: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM total GB: {props.total_memory / 1024**3:.2f}")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    print("\n--- nvidia-smi ---")
    try:
        out = subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT, text=True)
        print(out)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"No pude ejecutar nvidia-smi: {exc}")


if __name__ == "__main__":
    main()
