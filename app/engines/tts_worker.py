from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))

    from vieneu import Vieneu

    tts = Vieneu()
    audio = tts.infer(request["text"], voice=request.get("voice") or "Hải Đăng")
    tts.save(audio, request["output"])
    print(f"Đã lưu WAV 48 kHz: {request['output']}", flush=True)


if __name__ == "__main__":
    main()
