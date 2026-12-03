from __future__ import annotations

import argparse
from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải model vào Hugging Face cache cục bộ.")
    parser.add_argument("--ltx", action="store_true")
    parser.add_argument("--vieneu", action="store_true")
    args = parser.parse_args()
    if args.ltx:
        print("Đang tải checkpoint LTX-Video 2B FP8 và spatial upscaler...", flush=True)
        hf_hub_download("Lightricks/LTX-Video", filename="ltxv-2b-0.9.8-distilled-fp8.safetensors")
        hf_hub_download("Lightricks/LTX-Video", filename="ltxv-spatial-upscaler-0.9.8.safetensors")
        print("Đang tải PixArt text encoder...", flush=True)
        snapshot_download(
            "PixArt-alpha/PixArt-XL-2-1024-MS",
            allow_patterns=["text_encoder/*", "tokenizer/*"],
        )
    if args.vieneu:
        print("Đang tải checkpoint VieNeu-TTS v3 Turbo...", flush=True)
        snapshot_download("pnnbao-ump/VieNeu-TTS-v3-Turbo")
        print("Đang tải MOSS Audio Tokenizer...", flush=True)
        snapshot_download("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano")


if __name__ == "__main__":
    main()
