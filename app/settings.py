from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


APP_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = APP_ROOT / "data"
JOBS_ROOT = DATA_ROOT / "jobs"
HF_CACHE = DATA_ROOT / "huggingface"
LTX_CONFIG = APP_ROOT / "app" / "configs" / "ltxv-2b-0.9.8-distilled-fp8.yaml"


def _path(value: str | Path, fallback: Path) -> Path:
    candidate = Path(value) if value else fallback
    if not candidate.is_absolute():
        candidate = APP_ROOT / candidate
    return candidate.resolve()


def _hf_snapshot_contains(repo_id: str, required_files: dict[str, int]) -> bool:
    snapshots = (
        HF_CACHE
        / "hub"
        / f"models--{repo_id.replace('/', '--')}"
        / "snapshots"
    )
    if not snapshots.is_dir():
        return False
    for snapshot in snapshots.iterdir():
        if snapshot.is_dir() and all(
            (snapshot / filename).is_file()
            and (snapshot / filename).stat().st_size >= minimum_size
            for filename, minimum_size in required_files.items()
        ):
            return True
    return False


@dataclass(frozen=True)
class Settings:
    ltx_repo: Path
    ltx_python: Path
    ltx_config: Path
    vieneu_repo: Path
    vieneu_python: Path
    musetalk_repo: Path
    musetalk_python: Path
    musetalk_version: str
    ffmpeg_bin: Path | None
    max_video_seconds: int

    @classmethod
    def load(cls) -> "Settings":
        file = APP_ROOT / "settings.json"
        raw: dict[str, Any] = {}
        if file.exists():
            try:
                raw = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Không đọc được settings.json: {exc}") from exc

        ltx_repo = _path(raw.get("ltx_repo", "models/LTX-Video"), APP_ROOT / "models/LTX-Video")
        vieneu_repo = _path(raw.get("vieneu_repo", "models/VieNeu-TTS"), APP_ROOT / "models/VieNeu-TTS")
        musetalk_repo = _path(raw.get("musetalk_repo", "models/MuseTalk"), APP_ROOT / "models/MuseTalk")
        ffmpeg_setting = raw.get("ffmpeg_bin", "tools/ffmpeg/bin")
        ffmpeg_bin = _path(ffmpeg_setting, APP_ROOT / "tools/ffmpeg/bin") if ffmpeg_setting else None

        version = str(raw.get("musetalk_version", "v15")).lower()
        if version not in {"v15", "v1"}:
            version = "v15"

        return cls(
            ltx_repo=ltx_repo,
            ltx_python=_path(raw.get("ltx_python", ".venvs/ltx/Scripts/python.exe"), APP_ROOT / ".venvs/ltx/Scripts/python.exe"),
            ltx_config=APP_ROOT / "app" / "configs" / "ltxv-2b-0.9.8-distilled-fp8.yaml",
            vieneu_repo=vieneu_repo,
            vieneu_python=_path(raw.get("vieneu_python", ".venvs/vieneu/Scripts/python.exe"), APP_ROOT / ".venvs/vieneu/Scripts/python.exe"),
            musetalk_repo=musetalk_repo,
            musetalk_python=_path(raw.get("musetalk_python", ".venvs/musetalk/Scripts/python.exe"), APP_ROOT / ".venvs/musetalk/Scripts/python.exe"),
            musetalk_version=version,
            ffmpeg_bin=ffmpeg_bin,
            max_video_seconds=max(3, min(60, int(raw.get("max_video_seconds", 30)))),
        )

    def ffmpeg_executable(self) -> Path | None:
        if self.ffmpeg_bin:
            candidate = self.ffmpeg_bin / "ffmpeg.exe" if self.ffmpeg_bin.is_dir() else self.ffmpeg_bin
            if candidate.exists():
                return candidate.resolve()
        found = shutil.which("ffmpeg")
        return Path(found).resolve() if found else None

    def muse_weights(self) -> tuple[Path, Path]:
        if self.musetalk_version == "v1":
            model_dir = self.musetalk_repo / "models" / "musetalk"
            return model_dir / "pytorch_model.bin", model_dir / "musetalk.json"
        model_dir = self.musetalk_repo / "models" / "musetalkV15"
        return model_dir / "unet.pth", model_dir / "musetalk.json"

    def readiness(self) -> list[dict[str, str]]:
        ffmpeg = self.ffmpeg_executable()
        unet, unet_config = self.muse_weights()
        muse_assets = [
            unet,
            unet_config,
            self.musetalk_repo
            / "musetalk"
            / "utils"
            / "face_detection"
            / "detection"
            / "sfd"
            / "s3fd.pth",
            self.musetalk_repo / "models" / "sd-vae" / "config.json",
            self.musetalk_repo / "models" / "sd-vae" / "diffusion_pytorch_model.bin",
            self.musetalk_repo / "models" / "whisper" / "config.json",
            self.musetalk_repo / "models" / "whisper" / "pytorch_model.bin",
            self.musetalk_repo / "models" / "whisper" / "preprocessor_config.json",
            self.musetalk_repo / "models" / "dwpose" / "dw-ll_ucoco_384.pth",
            self.musetalk_repo / "models" / "syncnet" / "latentsync_syncnet.pt",
            self.musetalk_repo / "models" / "face-parse-bisent" / "79999_iter.pth",
            self.musetalk_repo / "models" / "face-parse-bisent" / "resnet18-5c106cde.pth",
        ]
        sfd_weights = muse_assets[2]
        missing_muse_assets = [
            path
            for path in muse_assets
            if not path.is_file()
            or (path == sfd_weights and path.stat().st_size < 10_000_000)
        ]
        checks = [
            ("LTX-Video", self.ltx_repo / "inference.py", "Chưa tải source LTX-Video"),
            ("Python LTX", self.ltx_python, "Chưa tạo môi trường .venvs/ltx"),
            ("VieNeu-TTS", self.vieneu_repo / "pyproject.toml", "Chưa tải source VieNeu-TTS"),
            ("Python VieNeu", self.vieneu_python, "Chưa tạo môi trường .venvs/vieneu"),
            ("MuseTalk", self.musetalk_repo / "scripts" / "inference.py", "Chưa tải source MuseTalk"),
            ("Python MuseTalk", self.musetalk_python, "Chưa tạo môi trường .venvs/musetalk"),
            ("FFmpeg", ffmpeg, "Cài FFmpeg hoặc cấu hình ffmpeg_bin trong settings.json"),
        ]
        result: list[dict[str, str]] = []
        for name, path, missing in checks:
            good = bool(path and path.exists())
            result.append({"name": name, "state": "ready" if good else "missing", "detail": str(path) if good else missing})
        result.append({
            "name": "Trọng số MuseTalk",
            "state": "missing" if missing_muse_assets else "ready",
            "detail": f"Thiếu {len(missing_muse_assets)} tệp. Chạy setup.ps1 -WithWeights." if missing_muse_assets else "Đã có weights và các model phụ trợ.",
        })
        result.append({
            "name": "Trọng số LTX / VieNeu",
            "state": "download-on-first-use",
            "detail": "Tải tự động từ Hugging Face ở lần chạy đầu; dùng cache cục bộ trong data/huggingface.",
        })
        local_model_requirements = {
            "LTX-Video": (
                "Lightricks/LTX-Video",
                {
                    "ltxv-2b-0.9.8-distilled-fp8.safetensors": 1_000_000_000,
                    "ltxv-spatial-upscaler-0.9.8.safetensors": 100_000_000,
                },
            ),
            "T5 text encoder": (
                "PixArt-alpha/PixArt-XL-2-1024-MS",
                {
                    "text_encoder/config.json": 1,
                    "text_encoder/model-00001-of-00002.safetensors": 1_000_000_000,
                    "text_encoder/model-00002-of-00002.safetensors": 1_000_000_000,
                    "tokenizer/spiece.model": 100_000,
                },
            ),
            "VieNeu-TTS": (
                "pnnbao-ump/VieNeu-TTS-v3-Turbo",
                {
                    "update/config.json": 1,
                    "update/model.safetensors": 100_000_000,
                    "update/tokenizer.json": 1_000,
                    "denoiser.onnx": 10_000_000,
                    "speaker_encoder.onnx": 10_000_000,
                },
            ),
            "MOSS Audio Tokenizer": (
                "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano",
                {
                    "config.json": 1,
                    "model-00001-of-00001.safetensors": 10_000_000,
                },
            ),
        }
        missing_local_models = [
            name
            for name, (repo_id, required_files) in local_model_requirements.items()
            if not _hf_snapshot_contains(repo_id, required_files)
        ]
        result[-1] = {
            "name": "Local AI model weights",
            "state": "missing" if missing_local_models else "ready",
            "detail": (
                "Missing local cache: " + ", ".join(missing_local_models)
                if missing_local_models
                else "LTX, T5, VieNeu-TTS and MOSS weights are cached locally."
            ),
        }
        return result


def ensure_data_dirs() -> None:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
