from __future__ import annotations

import random
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from app.jobs import Job, jobs
from app.pipeline import render_job
from app.settings import APP_ROOT, JOBS_ROOT, Settings, ensure_data_dirs


app = FastAPI(title="Local Video Studio", docs_url=None, redoc_url=None)
PAGE = APP_ROOT / "app" / "templates" / "index.html"
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_SIZES = {(640, 384), (768, 512), (1280, 720)}
SPEECH_MARKER = re.compile(
    r"(?:nói(?:\s+rằng)?|đọc|lời\s+thoại|dialogue|says?|speaks?)\s*[:：]\s*(?:\"([^\"\r\n]+)\"|“([^”\r\n]+)”|'([^'\r\n]+)'|‘([^’\r\n]+)’|([^\r\n]+))",
    re.IGNORECASE,
)
DEFAULT_MOTION_PROMPT = (
    "Use a wide full-body establishing shot with ample landscape visible; keep the character at about 48% of frame height and do not zoom in. "
    "A friendly character speaks naturally with balanced posture, its head centered over its torso and its neck aligned. "
    "It gently shifts weight between both legs, makes one small step to each side and returns to center, "
    "alternates relaxed open-hand gestures, and adds subtle shoulder movement, small nods, and natural blinks. "
    "The camera smoothly tracks the character with a stable horizon. "
    "Give the visible background gentle continuous motion: clouds drift, foliage sways, and water ripples where present. "
    "Keep the same character design, face unobstructed, upright posture, and aligned neck; use one continuous shot without cuts."
)
BODY_MOTION_PROMPT = (
    "Give the robot a short, natural presenter sequence: keep it upright with its head centered over its torso and neck aligned; "
    "gently transfer weight from one leg to the other, make one small in-place step and return to center, "
    "alternate relaxed open-palm gestures at chest height, and add subtle shoulder movement, small nods, and natural blinks. "
    "Keep the full robot visible; avoid holding a one-sided lean or making large, abrupt movements."
)
POSTURE_PROMPT = (
    "Keep the character upright and balanced, with its head centered above its torso and its neck joint aligned; "
    "avoid a sustained one-sided lean."
)
CAMERA_MOTION_PROMPT = "Use a subtle, smooth tracking pan with gentle parallax and a stable, level horizon."
COMPOSITION_PROMPT = (
    "Use a wide full-body establishing shot with ample landscape visible; keep the character at about 48% of frame height "
    "and avoid close-ups or zoom-ins."
)
SCENE_MOTION_PROMPT = (
    "Give visible background elements gentle continuous motion such as drifting clouds, swaying foliage, "
    "or rippling water where present."
)
BODY_ACTION_RE = re.compile(
    r"\b(walk\w*|step\w*|run\w*|dance\w*|jump\w*|bounce\w*|pivot\w*|"
    r"turns? around|shifts? (?:its|their|the) weight|changes? posture|"
    r"bước\w*|đi\s+bộ|nhảy\w*|xoay\w*|đổi\s+tư\s+thế)\b",
    re.IGNORECASE,
)
CAMERA_RE = re.compile(r"\b(camera|tracking|track\w*|pan\w*|dolly|zoom|parallax|fixed camera|steady camera)\b", re.IGNORECASE)
COMPOSITION_RE = re.compile(
    r"\b(wide|establishing|medium shot|full[- ]body|close[- ]up|closeup|zoom)\b|wide\s+shot|khung\s+cảnh\s+rộng",
    re.IGNORECASE,
)
SCENE_MOTION_RE = re.compile(
    r"\b(background|environment|scenery|cloud\w*|water|lake|river|foliage|leaves|leaf|flowers?|"
    r"plants?|trees?|wind|breeze|bối\s+cảnh|mây|nước|cây|hoa)\b.{0,60}\b(mov\w*|motion|"
    r"drift\w*|ripple\w*|sway\w*|flow\w*|flutter\w*|billow\w*)\b|"
    r"\b(mov\w*|motion|drift\w*|ripple\w*|sway\w*|flow\w*|flutter\w*|billow\w*)\b.{0,60}"
    r"\b(background|environment|scenery|cloud\w*|water|lake|river|foliage|leaves|leaf|flowers?|"
    r"plants?|trees?|wind|breeze|bối\s+cảnh|mây|nước|cây|hoa)\b|\bparallax\b",
    re.IGNORECASE,
)
EXPLICIT_STILL_RE = re.compile(
    r"\b(stands? still|stationary|no movement|without moving|does not move|motionless|locked-off|"
    r"tripod-locked|static background|static camera|still camera|stays? in place|remains? in place|"
    r"standing in place)\b|đứng\s+yên|không\s+cử\s+động|tĩnh",
    re.IGNORECASE,
)


def ensure_dynamic_motion(prompt: str) -> str:
    prompt = re.sub(r"\s+", " ", prompt).strip()
    if not prompt:
        return DEFAULT_MOTION_PROMPT
    if EXPLICIT_STILL_RE.search(prompt):
        return prompt

    additions: list[str] = []
    has_body_action = bool(BODY_ACTION_RE.search(prompt))
    has_posture = bool(
        re.search(r"\b(upright|balanced|neck|posture)\b|thẳng|cân\s+bằng|cổ", prompt, re.IGNORECASE)
    )
    if not has_body_action:
        additions.append(BODY_MOTION_PROMPT)
    elif not has_posture:
        additions.append(POSTURE_PROMPT)
    if not CAMERA_RE.search(prompt):
        additions.append(CAMERA_MOTION_PROMPT)
    if not COMPOSITION_RE.search(prompt):
        additions.append(COMPOSITION_PROMPT)
    if not SCENE_MOTION_RE.search(prompt):
        additions.append(SCENE_MOTION_PROMPT)
    return f"{prompt.rstrip(' .')}. {' '.join(additions)}" if additions else prompt


def split_prompt(text: str) -> tuple[str, str]:
    match = SPEECH_MARKER.search(text)
    if not match:
        return "", text.strip()
    narration = next((part for part in match.groups() if part is not None), "").strip()
    motion_prompt = f"{text[:match.start()]} {text[match.end():]}"
    # Users often paste the same dialogue again as a separate speech section.
    # Keep it for TTS once, but do not feed the transcript or audio-only notes
    # to LTX as visual direction.
    normalized_narration = re.sub(r"\s+", " ", narration).strip()
    motion_prompt = re.sub(
        re.escape(normalized_narration), " ", motion_prompt, count=1, flags=re.IGNORECASE
    )
    motion_prompt = re.sub(
        r"(?im)^\s*[-•]\s*(?:âm thanh|audio|voice(?:over)?|giọng đọc)\b[^\r\n]*",
        " ",
        motion_prompt,
    )
    motion_prompt = re.sub(r"\s+", " ", motion_prompt).strip(" ,;—–-\t\r\n")
    return narration, ensure_dynamic_motion(motion_prompt)


@app.on_event("startup")
def startup() -> None:
    ensure_data_dirs()


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict:
    try:
        components = Settings.load().readiness()
        return {"components": components, "can_render": all(item["state"] != "missing" for item in components)}
    except RuntimeError as exc:
        return {"components": [], "can_render": False, "error": str(exc)}


@app.post("/api/render")
async def start_render(
    image: UploadFile = File(...),
    scene: UploadFile | None = File(None),
    narration: str = Form(""),
    motion_prompt: str = Form(""),
    prompt_text: str = Form(""),
    character_scale: int = Form(60),
    voice: str = Form("Hải Đăng"),
    resolution: str = Form("768x512"),
    seed: int | None = Form(None),
) -> dict:
    narration = narration.strip()
    motion_prompt = motion_prompt.strip()
    prompt_text = prompt_text.strip()
    if prompt_text:
        extracted_narration, extracted_motion = split_prompt(prompt_text)
        narration = narration or extracted_narration
        motion_prompt = motion_prompt or extracted_motion
    if not narration:
        raise HTTPException(status_code=400, detail="Hãy nhập lời thoại hoặc thêm câu theo dạng ‘Robot nói: Xin chào…’ vào prompt tổng.")
    if not motion_prompt:
        raise HTTPException(status_code=400, detail="Hãy nhập prompt mô tả chuyển động hoặc prompt tổng.")
    motion_prompt = ensure_dynamic_motion(motion_prompt)
    if not 25 <= character_scale <= 100:
        raise HTTPException(status_code=400, detail="Kích thước nhân vật phải từ 25% đến 100%.")
    if len(narration) > 6000:
        raise HTTPException(status_code=400, detail="Lời thoại tối đa 6.000 ký tự.")
    if len(motion_prompt) > 1800:
        raise HTTPException(status_code=400, detail="Prompt tối đa 1.800 ký tự.")

    suffix = Path(image.filename or "image.png").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="Ảnh cần ở định dạng PNG, JPG hoặc WebP.")
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Tệp tải lên không phải ảnh.")
    scene_suffix = None
    if scene is not None and scene.filename:
        scene_suffix = Path(scene.filename).suffix.lower()
        if scene_suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=400, detail="Ảnh bối cảnh cần ở định dạng PNG, JPG hoặc WebP.")
        if scene.content_type and not scene.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Tệp bối cảnh tải lên không phải ảnh.")
    normalized_resolution = re.sub(r"\s+", "", (resolution or "").strip().lower())
    normalized_resolution = normalized_resolution.replace("×", "x").replace("✕", "x")
    match = re.fullmatch(r"(\d{3,4})x(\d{3,4})", normalized_resolution)
    if match is None:
        raise HTTPException(status_code=400, detail="Độ phân giải không hợp lệ.")
    width, height = (int(value) for value in match.groups())
    if (width, height) not in ALLOWED_SIZES:
        supported = ", ".join(f"{w}x{h}" for w, h in sorted(ALLOWED_SIZES))
        raise HTTPException(
            status_code=400,
            detail=f"Độ phân giải '{resolution}' không được hỗ trợ. Các mức hiện có: {supported}.",
        )

    settings = Settings.load()
    missing = [c for c in settings.readiness() if c["state"] == "missing"]
    if missing:
        raise HTTPException(status_code=409, detail="Cần hoàn tất cài đặt trước:\n" + "\n".join(f"• {c['name']}: {c['detail']}" for c in missing))

    contents = await image.read(25 * 1024 * 1024 + 1)
    if len(contents) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá 25 MB.")
    scene_contents = None
    if scene is not None and scene_suffix is not None:
        scene_contents = await scene.read(25 * 1024 * 1024 + 1)
        if not scene_contents:
            raise HTTPException(status_code=400, detail="Ảnh bối cảnh bị trống.")
        if len(scene_contents) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Ảnh bối cảnh vượt quá 25 MB.")
    job_id = uuid.uuid4().hex
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    image_path = job_dir / f"source{suffix}"
    image_path.write_bytes(contents)
    scene_path = None
    if scene_contents is not None and scene_suffix is not None:
        scene_path = job_dir / f"scene{scene_suffix}"
        scene_path.write_bytes(scene_contents)
    actual_seed = seed if seed is not None else random.randint(0, 2**31 - 1)

    def work(job: Job) -> None:
        render_job(
            job,
            image_path=image_path,
            narration=narration,
            motion_prompt=motion_prompt,
            voice=voice,
            width=width,
            height=height,
            seed=actual_seed,
            on_update=lambda **values: jobs.update(job_id, **values),
            on_log=lambda line: jobs.log(job_id, line),
            scene_path=scene_path,
            character_scale=character_scale / 100.0,
        )

    try:
        job = jobs.create(job_id, work)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job": job.public()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy job.")
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy job trong phiên app hiện tại.")
    data = job.public()
    data["logs"] = list(job.logs)
    return data


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    job = jobs.get(job_id)
    if not job or not job.output_path or not Path(job.output_path).exists():
        raise HTTPException(status_code=404, detail="Video chưa sẵn sàng.")
    return FileResponse(job.output_path, media_type="video/mp4", filename="FINAL.mp4", content_disposition_type="inline")


@app.get("/api/jobs/{job_id}/audio")
def get_audio(job_id: str) -> FileResponse:
    job = jobs.get(job_id)
    if not job or not job.audio_path or not Path(job.audio_path).exists():
        raise HTTPException(status_code=404, detail="voice.wav chưa sẵn sàng.")
    return FileResponse(job.audio_path, media_type="audio/wav", filename="voice.wav")
