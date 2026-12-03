from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable, Sequence

from app.jobs import Job
from app.settings import APP_ROOT, DATA_ROOT, HF_CACHE, Settings


LineHandler = Callable[[str], None]
LTX_NEGATIVE_PROMPT = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, frozen pose, sustained one-sided lean, "
    "warped neck, stretched neck, detached head, misaligned head and torso, horizontal seams, torn anatomy, extra limbs, "
    "duplicate mouth, multiple mouths, overlapping mouths, duplicate facial features, extreme close-up, zoomed-in framing, cropped body"
)


def _run(
    command: Sequence[str | Path],
    *,
    cwd: Path,
    env: dict[str, str],
    on_line: LineHandler,
) -> None:
    command_line = [str(part) for part in command]
    on_line("Chạy: " + subprocess.list2cmdline(command_line))
    try:
        process = subprocess.Popen(
            command_line,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise RuntimeError(f"Không khởi chạy được {command_line[0]}: {exc}") from exc

    tail: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            tail[:] = tail[-80:]
            on_line(line)
    exit_code = process.wait()
    if exit_code != 0:
        details = "\n".join(tail)
        raise RuntimeError(f"Lệnh kết thúc với mã {exit_code}.\n{details}" if details else f"Lệnh kết thúc với mã {exit_code}.")


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    except (wave.Error, OSError, ZeroDivisionError) as exc:
        raise RuntimeError(f"Không đọc được WAV do VieNeu tạo: {exc}") from exc


def _video_stream_duration(path: Path, ffmpeg: Path) -> float | None:
    probe = shutil.which("ffprobe")
    if not probe:
        companion = ffmpeg.with_name("ffprobe.exe" if ffmpeg.suffix.lower() == ".exe" else "ffprobe")
        if companion.is_file():
            probe = str(companion)
    if not probe:
        return None

    result = subprocess.run(
        [
            probe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.strip().splitlines()[0])
    except (IndexError, ValueError):
        return None


def _video_frames(seconds: float, fps: int = 25) -> int:
    requested = max(9, math.ceil((seconds + 0.35) * fps))
    return ((requested - 1 + 7) // 8) * 8 + 1


def _check_ready(settings: Settings) -> None:
    hard = [item for item in settings.readiness() if item["state"] == "missing"]
    if hard:
        items = "\n".join(f"• {item['name']}: {item['detail']}" for item in hard)
        raise RuntimeError("Chưa đủ thành phần để chạy pipeline:\n" + items)


def render_job(
    job: Job,
    *,
    image_path: Path,
    narration: str,
    motion_prompt: str,
    voice: str,
    width: int,
    height: int,
    seed: int,
    on_update: Callable[..., None],
    on_log: LineHandler,
    scene_path: Path | None = None,
    character_scale: float = 0.60,
) -> None:
    settings = Settings.load()
    _check_ready(settings)
    job_dir = image_path.parent
    voice_wav = job_dir / "voice.wav"
    ltx_dir = job_dir / "ltx"
    muse_dir = job_dir / "musetalk"
    ltx_dir.mkdir(parents=True, exist_ok=True)
    muse_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TORCH_HOME"] = str(DATA_ROOT / "torch")
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    env["PYTHONUTF8"] = "1"
    ffmpeg = settings.ffmpeg_executable()
    assert ffmpeg is not None
    ffmpeg_bin = ffmpeg.parent
    env["PATH"] = str(ffmpeg_bin) + os.pathsep + env.get("PATH", "")

    on_update(stage="Tạo giọng tiếng Việt", progress=8, message="VieNeu-TTS đang tổng hợp giọng đọc 48 kHz.")
    tts_request = job_dir / "tts-request.json"
    tts_request.write_text(
        json.dumps({"text": narration, "voice": voice, "output": str(voice_wav)}, ensure_ascii=False),
        encoding="utf-8",
    )
    _run(
        [settings.vieneu_python, APP_ROOT / "app" / "engines" / "tts_worker.py", "--request", tts_request],
        cwd=settings.vieneu_repo,
        env=env,
        on_line=on_log,
    )
    if not voice_wav.exists() or voice_wav.stat().st_size == 0:
        raise RuntimeError("VieNeu-TTS kết thúc nhưng không tạo được voice.wav.")

    duration = _wav_duration(voice_wav)
    if duration > settings.max_video_seconds:
        raise RuntimeError(
            f"Lời thoại dài {duration:.1f} giây, vượt giới hạn hiện tại "
            f"({settings.max_video_seconds} giây). Hãy rút ngắn lời thoại hoặc tăng max_video_seconds trong settings.json."
        )
    frames = _video_frames(duration)
    conditioning_image = image_path
    if scene_path is not None:
        conditioning_image = job_dir / "scene_condition.png"
        on_update(
            stage="Ghép ảnh nhân vật vào bối cảnh",
            progress=18,
            message="Đang tách nhân vật và đặt vào ảnh bối cảnh để làm khung hình đầu.",
        )
        _run(
            [
                settings.musetalk_python,
                APP_ROOT / "app" / "engines" / "compose_scene.py",
                "--character", image_path,
                "--scene", scene_path,
                "--output", conditioning_image,
                "--width", str(width),
                "--height", str(height),
                "--character_scale", str(character_scale),
            ],
            cwd=APP_ROOT,
            env=env,
            on_line=on_log,
        )
    on_update(stage="Tạo video từ ảnh", progress=20, message=f"LTX-Video tạo khoảng {frames / 25:.1f} giây hình chuyển động.")
    ltx_command = [
        settings.ltx_python,
        settings.ltx_repo / "inference.py",
        "--prompt", motion_prompt,
        "--negative_prompt", LTX_NEGATIVE_PROMPT,
        "--pipeline_config", settings.ltx_config,
        "--output_path", ltx_dir,
        "--seed", str(seed),
        "--height", str(height),
        "--width", str(width),
        "--num_frames", str(frames),
        "--frame_rate", "25",
        "--conditioning_media_paths", conditioning_image,
        "--conditioning_start_frames", "0",
        "--conditioning_strengths", "1.0",
        "--offload_to_cpu",
    ]
    _run(ltx_command, cwd=settings.ltx_repo, env=env, on_line=on_log)
    videos = sorted(ltx_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not videos:
        raise RuntimeError("LTX-Video không tạo ra MP4. Xem nhật ký để biết chi tiết.")
    source_video = videos[0]

    # LTX names outputs from the prompt, which can contain Vietnamese Unicode.
    # OpenCV's Windows imread often fails on Unicode paths, so give MuseTalk an
    # ASCII-only alias inside this job directory.
    muse_input_video = muse_dir / "source_video.mp4"
    shutil.copy2(source_video, muse_input_video)

    version = settings.musetalk_version
    unet_path, unet_config = settings.muse_weights()
    whisper_dir = settings.musetalk_repo / "models" / "whisper"
    muse_config = job_dir / "musetalk-input.yaml"
    task = {
        "video_path": str(muse_input_video.resolve()).replace("\\", "/"),
        "audio_path": str(voice_wav.resolve()).replace("\\", "/"),
        "result_name": "lipsynced.mp4",
    }
    # JSON is a YAML subset and is parsed by MuseTalk's OmegaConf loader.
    muse_config.write_text(json.dumps({"job": task}, ensure_ascii=False, indent=2), encoding="utf-8")
    on_update(
        stage="Khớp môi",
        progress=62,
        message="Kiểm tra đặc trưng miệng robot; khuôn mặt người sẽ dùng MuseTalk.",
    )
    muse_command = [
        settings.musetalk_python,
        "-m", "scripts.inference",
        "--inference_config", muse_config,
        "--result_dir", muse_dir,
        "--unet_model_path", unet_path,
        "--unet_config", unet_config,
        "--whisper_dir", whisper_dir,
        "--version", version,
        "--ffmpeg_path", ffmpeg_bin,
        "--fps", "25",
        "--use_float16",
        "--output_vid_name", "lipsynced.mp4",
    ]
    lipsynced = muse_dir / version / "lipsynced.mp4"

    # Stylized robots can pass MuseTalk's generic face detector and receive a
    # human-looking replacement mouth. Check for a detected cartoon mouth
    # first, and reserve MuseTalk for videos without those features.
    robot_command = [
        settings.musetalk_python,
        APP_ROOT / "app" / "engines" / "robot_lipsync.py",
        "--video", muse_input_video,
        "--audio", voice_wav,
        "--output", lipsynced,
        "--ffmpeg", ffmpeg,
        "--fps", "25",
        "--cartoon-only",
    ]
    lipsynced.parent.mkdir(parents=True, exist_ok=True)
    lipsynced.unlink(missing_ok=True)
    try:
        _run(robot_command, cwd=APP_ROOT, env=env, on_line=on_log)
    except RuntimeError as exc:
        if "ROBOT_TARGET_NOT_FOUND" not in str(exc):
            raise
        on_log("Cartoon mouth not found; trying the robot screen detector before MuseTalk.")
        screen_robot_command = robot_command[:-1]
        lipsynced.unlink(missing_ok=True)
        try:
            _run(screen_robot_command, cwd=APP_ROOT, env=env, on_line=on_log)
        except RuntimeError as screen_error:
            if "ROBOT_TARGET_NOT_FOUND" not in str(screen_error):
                raise
            on_log("No robot mouth target found; trying MuseTalk as a human-face fallback.")
            on_update(
                stage="Lip sync",
                progress=68,
                message="MuseTalk is syncing the face with voice.wav.",
            )
            lipsynced.unlink(missing_ok=True)
            try:
                _run(muse_command, cwd=settings.musetalk_repo, env=env, on_line=on_log)
            except RuntimeError as muse_error:
                if "MuseTalk detected a face in only" in str(muse_error):
                    raise RuntimeError(
                        "MuseTalk detected too few face frames to make a complete lip-sync video."
                    ) from muse_error
                raise
    if not lipsynced.exists() or lipsynced.stat().st_size == 0:
        raise RuntimeError(
            "Could not create a lip-sync video. Check the robot mouth detection and MuseTalk logs."
        )

    lip_video_duration = _video_stream_duration(lipsynced, ffmpeg)
    if lip_video_duration is not None and lip_video_duration < duration - 0.25:
        raise RuntimeError(
            f"Lip-sync produced only {lip_video_duration:.2f}s of video for {duration:.2f}s of speech. "
            "The job was stopped instead of exporting a truncated clip. Check whether the robot mouth was detected."
        )

    final_video = job_dir / "FINAL.mp4"
    on_update(stage="Đóng gói MP4", progress=90, message="FFmpeg ghép video với âm thanh WAV gốc.")
    _run(
        [
            ffmpeg, "-y", "-i", lipsynced, "-i", voice_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-ar", "48000", "-ac", "1", "-shortest", "-movflags", "+faststart", final_video,
        ],
        cwd=job_dir,
        env=env,
        on_line=on_log,
    )
    if not final_video.exists() or final_video.stat().st_size == 0:
        raise RuntimeError("FFmpeg không tạo được FINAL.mp4.")
    job.output_path = str(final_video)
    job.audio_path = str(voice_wav)

