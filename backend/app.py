from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import mimetypes
import os
import secrets
from pathlib import Path
from typing import Dict, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_agent import (
    generate_book_questions_with_ai,
    generate_quiz_with_ai,
    grade_quiz_with_ai,
    list_ollama_models,
    parse_voice_task_text,
    regenerate_single_question,
    suggest_domestic_tasks_with_ai,
    suggest_football_trainings_with_ai,
    suggest_writing_task_with_ai,
    test_ai_connection,
)
from database import (
    BASE_DIR,
    RELEASES_DIR,
    TRAINING_LIBRARY_DIR,
    TRAINING_TEMP_DIR,
    UPLOAD_DIR,
    cleanup_old_uploads,
    delete_library_video_safe,
    delete_upload_safe,
    generate_pair_code,
    get_conn,
    hash_secret,
    init_db,
    utc_now_iso,
    verify_secret,
)
from manager_ai import (
    build_full_report,
    compute_house_task_balance,
    export_report_csv,
    get_study_advisor_hint,
    get_task_history_hint,
)
from training_media import (
    download_video_from_link,
    get_ffmpeg_exe,
    is_android_playable_mp4,
    probe_video_duration,
    trim_video_to_library,
)

from cloud_sync import (
    is_cloud_sync_enabled,
    restore_from_cloud_if_configured,
    start_background_sync,
    stop_and_flush_sync,
    sync_to_cloud_once,
    trigger_immediate_cloud_sync,
)

restore_from_cloud_if_configured()
init_db()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    start_background_sync(interval_seconds=300)
    try:
        yield
    finally:
        stop_and_flush_sync()


app = FastAPI(title="Guardião Kids API", version="1.0.0", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _auto_sync_important_writes(request: Request, call_next):
    resp = await call_next(request)
    if (
        resp.status_code < 400
        and request.method in ("POST", "PUT", "DELETE", "PATCH")
        and request.url.path != "/api/child/heartbeat"
        and request.url.path not in ("/api/parent/login", "/api/parent/logout", "/api/parent/ai/test")
    ):
        trigger_immediate_cloud_sync(delay_seconds=3.0)
    return resp


# -------------------- Schemas --------------------

class LoginRequest(BaseModel):
    pin: str = Field(min_length=4, max_length=32)


class ChangePinRequest(BaseModel):
    current_pin: str = Field(min_length=4, max_length=32)
    new_pin: str = Field(min_length=4, max_length=32)
    parent_name: Optional[str] = None


class MonthlyGoalRequest(BaseModel):
    min_hours: int = Field(ge=1, le=300)
    max_hours: int = Field(ge=1, le=400)


class OverrideBalanceRequest(BaseModel):
    hours: int = Field(default=24, ge=1, le=168)


class CreateIdeaRequest(BaseModel):
    target_app: str = Field(default="parent", pattern="^(parent|child|both)$")
    content: str = Field(min_length=2, max_length=2000)


class UpdateIdeaRequest(BaseModel):
    target_app: Optional[str] = Field(default=None, pattern="^(parent|child|both)$")
    content: Optional[str] = Field(default=None, min_length=2, max_length=2000)
    status: Optional[str] = Field(default=None, pattern="^(pending|done)$")


class CreateChildRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    initial_minutes: int = Field(default=60, ge=0, le=1440)
    daily_base_minutes: int = Field(default=60, ge=0, le=1440)


class AdjustTimeRequest(BaseModel):
    delta_minutes: Optional[int] = Field(default=None, ge=-1440, le=1440)
    set_minutes: Optional[int] = Field(default=None, ge=0, le=1440)
    reason: str = Field(default="Ajuste manual do responsável", max_length=200)


class PunishmentRequest(BaseModel):
    is_punished: bool
    reason: str = Field(default="", max_length=240)
    duration_minutes: Optional[int] = Field(default=None, ge=1, le=10080)  # opcional: até 7 dias; None = até liberar manualmente


class UpdateControlsRequest(BaseModel):
    block_adult_sites: Optional[bool] = None
    block_youtube_18: Optional[bool] = None
    block_youtube_shorts: Optional[bool] = None
    block_short_videos_extra: Optional[bool] = None
    block_safesearch: Optional[bool] = None
    block_incognito_browsers: Optional[bool] = None
    custom_blocked_domains: Optional[str] = Field(default=None, max_length=4000)
    allowed_packages: Optional[str] = Field(default=None, max_length=2000)
    daily_base_minutes: Optional[int] = Field(default=None, ge=0, le=1440)


class TamperAlertRequest(BaseModel):
    alert_type: str = Field(min_length=2, max_length=60)
    message: str = Field(min_length=2, max_length=300)


class TaskCreateRequest(BaseModel):
    child_id: Optional[int] = None
    assignment_mode: str = Field(default="single", pattern="^(single|house|duo)$")
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    reward_minutes: int = Field(ge=1, le=600)
    proof_type: Optional[str] = Field(default=None, pattern="^(none|photo|video)$")
    require_photo: Optional[bool] = None
    require_before_approval: bool = False
    repeat_rule: Optional[str] = Field(default=None, pattern="^(once|daily|weekdays|custom)$")
    repeat_days: str = Field(default="", max_length=60)
    is_repeatable: Optional[bool] = None
    reservation_timeout_minutes: int = Field(default=60, ge=5, le=720)
    before_photo_instructions: str = Field(default="", max_length=400)
    after_photo_instructions: str = Field(default="", max_length=400)


class TaskUpdateRequest(BaseModel):
    child_id: Optional[int] = None
    assignment_mode: Optional[str] = Field(default=None, pattern="^(single|house|duo)$")
    title: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    reward_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    proof_type: Optional[str] = Field(default=None, pattern="^(none|photo|video)$")
    require_photo: Optional[bool] = None
    require_before_approval: Optional[bool] = None
    repeat_rule: Optional[str] = Field(default=None, pattern="^(once|daily|weekdays|custom)$")
    repeat_days: Optional[str] = Field(default=None, max_length=60)
    is_repeatable: Optional[bool] = None
    is_active: Optional[bool] = None
    reservation_timeout_minutes: Optional[int] = Field(default=None, ge=5, le=720)
    before_photo_instructions: Optional[str] = Field(default=None, max_length=400)
    after_photo_instructions: Optional[str] = Field(default=None, max_length=400)


class DuplicateTaskRequest(BaseModel):
    target_child_id: Optional[int] = None
    assignment_mode: Optional[str] = Field(default=None, pattern="^(single|house|duo)$")
    new_title: Optional[str] = Field(default=None, max_length=120)


class SuggestTasksRequest(BaseModel):
    context_hint: str = Field(default="", max_length=300)
    count: int = Field(default=5, ge=1, le=10)


class ParseVoiceTaskRequest(BaseModel):
    transcript: str = Field(min_length=2, max_length=500)


class ReviewSubmissionRequest(BaseModel):
    action: str = Field(pattern="^(approve|reject|reject_redo|reject_cancel)$")
    awarded_minutes: Optional[int] = Field(default=None, ge=0, le=600)
    feedback: str = Field(default="", max_length=300)


class PairDeviceRequest(BaseModel):
    pair_code: str = Field(min_length=4, max_length=12)
    device_model: str = Field(default="Android", max_length=120)


class ChildHeartbeatRequest(BaseModel):
    consumed_seconds: int = Field(default=0, ge=0, le=600)
    current_app: str = Field(default="", max_length=150)
    battery_level: Optional[int] = Field(default=None, ge=0, le=100)
    is_device_owner: bool = False
    accessibility_enabled: bool = False
    vpn_enabled: bool = False


class AiSettingsUpdateRequest(BaseModel):
    provider: str = Field(default="auto", pattern="^(auto|gemini|ollama|openai_compat|offline)$")
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    ollama_url: Optional[str] = None
    ollama_model: Optional[str] = None
    openai_base_url: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_model: Optional[str] = None


class GenerateQuizRequest(BaseModel):
    child_id: Optional[int] = None
    child_ids: Optional[list[int]] = None
    subject: str = Field(min_length=2, max_length=80)
    grade_level: str = Field(default="5º ano", max_length=40)
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")
    topic: str = Field(default="", max_length=200)
    title: str = Field(default="", max_length=140)
    question_count: int = Field(default=15, ge=3, le=30)
    question_format: str = Field(default="mixed", pattern="^(mixed|multiple_choice|open)$")
    include_reading_passage: bool = False
    reward_minutes: int = Field(default=40, ge=1, le=600)
    min_accuracy_pct: int = Field(default=70, ge=0, le=100)


class SuggestWritingRequest(BaseModel):
    theme_hint: str = Field(default="", max_length=200)
    min_lines: int = Field(default=10, ge=3, le=60)
    mode: str = Field(default="copy", pattern="^(copy|composition)$")


class CreateWritingTaskRequest(BaseModel):
    child_id: Optional[int] = None
    child_ids: Optional[list[int]] = None
    mode: str = Field(default="copy", pattern="^(copy|composition)$")
    theme: str = Field(min_length=2, max_length=160)
    reference_text: str = Field(default="", max_length=5000)
    min_lines: int = Field(default=10, ge=3, le=60)
    reward_minutes: int = Field(default=25, ge=1, le=600)


class CreateBookRequest(BaseModel):
    child_id: Optional[int] = None
    child_ids: Optional[list[int]] = None
    media_type: str = Field(default="book", pattern="^(book|movie)$")
    title: str = Field(default="", max_length=160)
    total_pages: int = Field(default=0, ge=0, le=2000)
    instructions: str = Field(default="", max_length=400)
    minutes_per_session: int = Field(default=15, ge=1, le=300)
    completion_bonus_minutes: int = Field(default=45, ge=1, le=600)
    qa_bonus_minutes: int = Field(default=60, ge=0, le=600)
    generate_ai_questions: bool = True


class UpdateWritingTaskRequest(BaseModel):
    child_id: Optional[int] = None
    mode: Optional[str] = Field(default=None, pattern="^(copy|composition)$")
    theme: Optional[str] = Field(default=None, min_length=2, max_length=160)
    reference_text: Optional[str] = Field(default=None, max_length=5000)
    min_lines: Optional[int] = Field(default=None, ge=3, le=60)
    reward_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    is_active: Optional[bool] = None


class UpdateBookRequest(BaseModel):
    child_id: Optional[int] = None
    media_type: Optional[str] = Field(default=None, pattern="^(book|movie)$")
    title: Optional[str] = Field(default=None, max_length=160)
    total_pages: Optional[int] = Field(default=None, ge=0, le=2000)
    instructions: Optional[str] = Field(default=None, max_length=400)
    minutes_per_session: Optional[int] = Field(default=None, ge=1, le=300)
    completion_bonus_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    qa_bonus_minutes: Optional[int] = Field(default=None, ge=0, le=600)
    regenerate_ai_questions: bool = False


class UpdateQuizRequest(BaseModel):
    child_id: Optional[int] = None
    title: Optional[str] = Field(default=None, min_length=1, max_length=140)
    subject: Optional[str] = Field(default=None, min_length=2, max_length=80)
    grade_level: Optional[str] = Field(default=None, max_length=40)
    difficulty: Optional[str] = Field(default=None, pattern="^(easy|medium|hard)$")
    topic: Optional[str] = Field(default=None, max_length=200)
    reward_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    min_accuracy_pct: Optional[int] = Field(default=None, ge=0, le=100)
    is_active: Optional[bool] = None


class EditQuestionRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=600)
    correct_answer: str = Field(min_length=1, max_length=200)
    explanation: str = Field(default="", max_length=500)
    options: Optional[list[str]] = None


class SubmitQuizAnswersRequest(BaseModel):
    answers: Dict[str, str] = Field(default_factory=dict)


class ReviewQuizAttemptRequest(BaseModel):
    action: str = Field(pattern="^(approve|reject)$")
    awarded_minutes: Optional[int] = Field(default=None, ge=0, le=600)
    feedback: str = Field(default="", max_length=400)
    auto_next_math: bool = False


class FetchTrainingLinkRequest(BaseModel):
    url: str = Field(min_length=8, max_length=1000)


class SaveTrimmedLibraryRequest(BaseModel):
    temp_filename: str = Field(min_length=4, max_length=200)
    source_url: str = Field(default="", max_length=1000)
    title: str = Field(min_length=1, max_length=140)
    description: str = Field(default="", max_length=500)
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: Optional[float] = Field(default=None, ge=0.0)
    default_goal: str = Field(default="", max_length=300)
    default_reward_minutes: int = Field(default=30, ge=1, le=600)


class CreateTrainingRequest(BaseModel):
    library_id: int
    child_id: Optional[int] = None
    assignment_mode: str = Field(default="single", pattern="^(single|duo)$")
    title: Optional[str] = Field(default=None, max_length=140)
    goal_text: Optional[str] = Field(default=None, max_length=300)
    reward_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    allow_slowmo_loop: bool = True


class UpdateTrainingRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=140)
    goal_text: Optional[str] = Field(default=None, max_length=300)
    reward_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    allow_slowmo_loop: Optional[bool] = None
    is_active: Optional[bool] = None


class SuggestTrainingsRequest(BaseModel):
    focus_hint: str = Field(default="", max_length=300)
    count: int = Field(default=4, ge=1, le=6)


# -------------------- Helpers & Auth --------------------

def log_event(conn, child_id: int, event_type: str, delta_seconds: int = 0, details: str = ""):
    conn.execute(
        "INSERT INTO activity_logs (child_id, event_type, delta_seconds, details, created_at) VALUES (?, ?, ?, ?, ?)",
        (child_id, event_type, delta_seconds, details, utc_now_iso()),
    )


def require_parent(x_parent_token: Optional[str] = Header(default=None)) -> str:
    if not x_parent_token:
        raise HTTPException(status_code=401, detail="Sessão do responsável não informada")
    with get_conn() as conn:
        row = conn.execute("SELECT token FROM parent_sessions WHERE token = ?", (x_parent_token,)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Sessão inválida ou expirada")
    return x_parent_token


def require_child(x_device_token: Optional[str] = Header(default=None)) -> dict:
    if not x_device_token:
        raise HTTPException(status_code=401, detail="Token do dispositivo ausente")
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM children WHERE device_token = ?", (x_device_token,)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Dispositivo não pareado")
    return dict(row)


def serialize_child(row) -> dict:
    d = dict(row)
    d["is_device_owner"] = bool(d["is_device_owner"])
    d["accessibility_enabled"] = bool(d["accessibility_enabled"])
    d["vpn_enabled"] = bool(d["vpn_enabled"])
    d["is_punished"] = bool(d["is_punished"])
    d["block_adult_sites"] = bool(d["block_adult_sites"])
    d["block_youtube_18"] = bool(d["block_youtube_18"])
    d["block_youtube_shorts"] = bool(d["block_youtube_shorts"])
    d["block_short_videos_extra"] = bool(d["block_short_videos_extra"])
    d["block_safesearch"] = bool(d.get("block_safesearch", 1))
    d["block_incognito_browsers"] = bool(d.get("block_incognito_browsers", 1))
    d["is_paired"] = bool(d["device_token"])
    d.pop("device_token", None)
    return d


def serialize_task(row, child_names: dict[int, str] | None = None) -> dict:
    d = dict(row)
    d["require_photo"] = bool(d.get("require_photo", d.get("proof_type") == "photo"))
    d["require_before_approval"] = bool(d.get("require_before_approval", 0))
    d["is_repeatable"] = bool(d.get("is_repeatable", d.get("repeat_rule") != "once"))
    d["is_active"] = bool(d["is_active"])
    d["assignment_mode"] = d.get("assignment_mode") or "single"
    d["proof_type"] = d.get("proof_type") or ("photo" if d["require_photo"] else "none")
    d["repeat_rule"] = d.get("repeat_rule") or ("daily" if d["is_repeatable"] else "once")
    d["repeat_days"] = d.get("repeat_days") or ""
    d["reservation_timeout_minutes"] = int(d.get("reservation_timeout_minutes") or 60)
    d["before_photo_instructions"] = d.get("before_photo_instructions") or ""
    d["after_photo_instructions"] = d.get("after_photo_instructions") or ""
    names = child_names or {}
    res_id = d.get("reserved_by_child_id")
    d["reserved_by_name"] = names.get(res_id) if res_id else None
    d["owner_child_name"] = names.get(d["child_id"]) if d.get("child_id") else None
    return d


def serialize_submission(row) -> dict:
    d = dict(row)
    after_file = d.get("after_media_filename") or d.get("photo_filename")
    before_file = d.get("before_media_filename")
    audio_file = d.get("parent_audio_filename")
    d["photo_url"] = f"/api/uploads/{after_file}" if after_file else None
    d["after_media_url"] = f"/api/uploads/{after_file}" if after_file else None
    d["before_media_url"] = f"/api/uploads/{before_file}" if before_file else None
    d["parent_audio_url"] = f"/api/uploads/{audio_file}" if audio_file else None
    d["is_duo"] = bool(d.get("is_duo", 0))
    return d


def expire_scheduled_punishments(conn):
    """Encerra automaticamente castigos com tempo programado quando o prazo acaba."""
    now = datetime.now(timezone.utc)
    rows = conn.execute(
        "SELECT id, punishment_until FROM children WHERE is_punished = 1 AND punishment_until IS NOT NULL"
    ).fetchall()
    for r in rows:
        try:
            until_dt = datetime.fromisoformat(r["punishment_until"])
            if now >= until_dt:
                conn.execute(
                    "UPDATE children SET is_punished = 0, punishment_reason = '', punishment_until = NULL WHERE id = ?",
                    (r["id"],),
                )
                log_event(conn, r["id"], "punishment_expired", 0, "Castigo programado encerrado automaticamente")
        except ValueError:
            pass


def expire_stale_reservations(conn):
    """Solta automaticamente reservas de Tarefas da Casa quando o filho enrolou além do tempo limite."""
    now = datetime.now(timezone.utc)
    rows = conn.execute(
        """
        SELECT id, reserved_by_child_id, reserved_at, reservation_timeout_minutes
        FROM tasks
        WHERE assignment_mode = 'house' AND reserved_by_child_id IS NOT NULL AND reserved_at IS NOT NULL
        """
    ).fetchall()
    for r in rows:
        # Não solta se já enviou Antes ou Depois e está aguardando o pai
        active_sub = conn.execute(
            """
            SELECT 1 FROM task_submissions
            WHERE task_id = ? AND child_id = ? AND status IN ('before_pending', 'after_pending')
            """,
            (r["id"], r["reserved_by_child_id"]),
        ).fetchone()
        if active_sub:
            continue
        try:
            reserved_dt = datetime.fromisoformat(r["reserved_at"])
            timeout_min = int(r["reservation_timeout_minutes"] or 60)
            if now - reserved_dt >= timedelta(minutes=timeout_min):
                conn.execute(
                    "UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL WHERE id = ?",
                    (r["id"],),
                )
        except ValueError:
            pass


async def save_uploaded_media(upload: UploadFile, prefix: str, allowed_kind: str) -> tuple[str, str]:
    raw = await upload.read()
    ext = Path(upload.filename or "").suffix.lower()
    if allowed_kind == "audio":
        if len(raw) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Áudio muito grande (máx 5 MB)")
        if ext not in (".m4a", ".mp3", ".ogg", ".wav", ".webm", ".aac"):
            ext = ".m4a"
        media_type = "audio"
    elif allowed_kind == "video":
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Vídeo curto muito grande (máx 25 MB)")
        if ext not in (".mp4", ".mov", ".webm", ".3gp"):
            ext = ".mp4"
        media_type = "video"
    else:
        if len(raw) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Foto muito grande (máx 12 MB)")
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        media_type = "photo"

    filename = f"{prefix}_{secrets.token_hex(8)}{ext}"
    (UPLOAD_DIR / filename).write_bytes(raw)
    cleanup_old_uploads(3)
    return filename, media_type


def purge_submission_media(conn, sub_row, keep_before: bool = False, keep_audio: bool = True):
    """Apaga fotos/vídeos do disco assim que avaliados para não consumir memória."""
    updates = []
    if not keep_before and sub_row["before_media_filename"]:
        delete_upload_safe(sub_row["before_media_filename"])
        updates.append("before_media_filename = NULL")
    if sub_row["after_media_filename"]:
        delete_upload_safe(sub_row["after_media_filename"])
        updates.append("after_media_filename = NULL")
    if sub_row["photo_filename"]:
        delete_upload_safe(sub_row["photo_filename"])
        updates.append("photo_filename = NULL")
    if not keep_audio and sub_row["parent_audio_filename"]:
        delete_upload_safe(sub_row["parent_audio_filename"])
        updates.append("parent_audio_filename = NULL")
    if updates:
        conn.execute(f"UPDATE task_submissions SET {', '.join(updates)} WHERE id = ?", (sub_row["id"],))


def serialize_ai_settings_public(row) -> dict:
    d = dict(row)
    d["has_gemini_key"] = bool(d.get("gemini_api_key"))
    d["has_openai_key"] = bool(d.get("openai_api_key"))
    d["gemini_api_key"] = ""
    d["openai_api_key"] = ""
    return d


def serialize_quiz(row, include_answers: bool = True, child_names: dict[int, str] | None = None) -> dict:
    d = dict(row)
    d["is_active"] = bool(d["is_active"])
    d["child_name"] = (child_names or {}).get(d["child_id"], d.get("child_name") or "")
    questions = json.loads(d.pop("questions_json", "[]") or "[]")
    if not include_answers:
        safe_q = []
        for q in questions:
            safe_q.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "prompt": q["prompt"],
                    "options": q.get("options", []),
                    "skill_tag": q.get("skill_tag", ""),
                }
            )
        d["questions"] = safe_q
    else:
        d["questions"] = questions
    return d


def serialize_quiz_attempt(row) -> dict:
    d = dict(row)
    d["answers"] = json.loads(d.pop("answers_json", "{}") or "{}")
    d["grading"] = json.loads(d.pop("grading_json", "[]") or "[]")
    d["parent_audio_url"] = f"/api/uploads/{d['parent_audio_filename']}" if d.get("parent_audio_filename") else None
    return d


def serialize_writing_task(row, child_names: dict[int, str] | None = None) -> dict:
    d = dict(row)
    d["is_active"] = bool(d.get("is_active", 1))
    d["child_name"] = (child_names or {}).get(d["child_id"], "")
    return d


def serialize_writing_submission(row) -> dict:
    d = dict(row)
    d["photo_url"] = f"/api/uploads/{d['photo_filename']}" if d.get("photo_filename") else None
    d["parent_audio_url"] = f"/api/uploads/{d['parent_audio_filename']}" if d.get("parent_audio_filename") else None
    return d


def serialize_book(row, child_names: dict[int, str] | None = None) -> dict:
    d = dict(row)
    d["media_type"] = d.get("media_type") or "book"
    d["qa_bonus_minutes"] = int(d.get("qa_bonus_minutes") if d.get("qa_bonus_minutes") is not None else 60)
    d["verification_questions"] = json.loads(d.pop("verification_questions_json", "[]") or "[]")
    total = max(1, int(d.get("total_pages") or 1))
    cur = min(total, max(0, int(d.get("current_page") or 0)))
    d["progress_pct"] = round((cur / total) * 100.0, 1) if int(d.get("total_pages") or 0) > 0 else 0.0
    d["child_name"] = (child_names or {}).get(d["child_id"], "")
    d["cover_photo_url"] = f"/api/uploads/{d['cover_photo_filename']}" if d.get("cover_photo_filename") else None
    d["instructions"] = d.get("instructions") or ""
    return d


def serialize_book_log(row) -> dict:
    d = dict(row)
    d["book_media_type"] = d.get("book_media_type") or "book"
    d["qa_bonus_requested"] = bool(d.get("qa_bonus_requested", 0))
    d["book_qa_bonus_minutes"] = int(d.get("book_qa_bonus_minutes") or 0)
    d["qa_answers"] = json.loads(d.pop("qa_answers_json", "[]") or "[]")
    raw_qs = d.pop("book_questions_json", None)
    d["book_questions"] = json.loads(raw_qs or "[]") if raw_qs else []
    qa_files = json.loads(d.pop("qa_audio_filenames_json", "[]") or "[]")
    d["qa_audio_urls"] = [f"/api/uploads/{fn}" if fn else None for fn in qa_files]
    d["audio_url"] = f"/api/uploads/{d['audio_filename']}" if d.get("audio_filename") else None
    d["parent_audio_url"] = f"/api/uploads/{d['parent_audio_filename']}" if d.get("parent_audio_filename") else None
    return d


def serialize_library_item(row) -> dict:
    d = dict(row)
    fn = d.get("video_filename") or ""
    if fn.startswith("yt:"):
        yt_id = fn[3:]
        st = int(float(d.get("trim_start_sec") or 0))
        en = int(float(d.get("trim_end_sec") or 0)) if d.get("trim_end_sec") is not None else 0
        d["video_mode"] = "youtube_embed"
        d["youtube_id"] = yt_id
        d["video_url"] = f"/api/training/yt-player/{yt_id}?start={st}&end={en}&loop=1&locked=0"
    else:
        d["video_mode"] = "mp4"
        d["youtube_id"] = ""
        d["video_url"] = f"/api/training/library/{fn}" if fn else None
    return d


def serialize_training(row, child_names: dict[int, str] | None = None) -> dict:
    d = dict(row)
    d["allow_slowmo_loop"] = bool(d.get("allow_slowmo_loop", 1))
    d["is_active"] = bool(d.get("is_active", 1))
    fn = d.get("lib_video_filename") or ""
    if fn.startswith("yt:"):
        yt_id = fn[3:]
        st = int(float(d.get("lib_trim_start_sec") or 0))
        en = int(float(d.get("lib_trim_end_sec") or 0)) if d.get("lib_trim_end_sec") is not None else 0
        d["video_mode"] = "youtube_embed"
        d["youtube_id"] = yt_id
        d["trim_start_sec"] = st
        d["trim_end_sec"] = en
        d["model_video_url"] = f"/api/training/yt-player/{yt_id}?start={st}&end={en}&loop=1&locked=1"
    else:
        d["video_mode"] = "mp4"
        d["youtube_id"] = ""
        d["model_video_url"] = f"/api/training/library/{fn}" if fn else None
    names = child_names or {}
    d["owner_child_name"] = names.get(d["child_id"]) if d.get("child_id") else None
    return d


def serialize_training_submission(row) -> dict:
    d = dict(row)
    d["video_url"] = f"/api/uploads/{d['video_filename']}" if d.get("video_filename") else None
    d["parent_audio_url"] = f"/api/uploads/{d['parent_audio_filename']}" if d.get("parent_audio_filename") else None
    d["is_duo"] = bool(d.get("is_duo", 0))
    return d


# -------------------- Public / Auth Endpoints --------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "time": utc_now_iso()}


@app.post("/api/parent/cloud/flush-now")
def parent_flush_cloud_backup(_=Depends(require_parent)):
    """Forca backup imediato do guardiao.db para o Dataset privado ANTES de qualquer deploy/atualizacao."""
    sync_to_cloud_once(force=True)
    return {"ok": True, "synced_at": utc_now_iso()}


_LOGIN_FAILURES: dict[str, list[float]] = {}
_LOGIN_WINDOW_SEC = 900.0  # 15 minutos
_LOGIN_MAX_ATTEMPTS = 5


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if fwd:
        return fwd
    return request.client.host if request.client else "unknown"


@app.post("/api/parent/login")
def parent_login(payload: LoginRequest, request: Request):
    ip = _client_ip(request)
    now_ts = datetime.now(timezone.utc).timestamp()
    recent_fails = [t for t in _LOGIN_FAILURES.get(ip, []) if now_ts - t < _LOGIN_WINDOW_SEC]
    _LOGIN_FAILURES[ip] = recent_fails
    if len(recent_fails) >= _LOGIN_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=429,
            detail="Muitas tentativas de PIN incorreto. Aguarde 15 minutos e tente novamente.",
        )

    with get_conn() as conn:
        settings = conn.execute("SELECT * FROM parent_settings WHERE id = 1").fetchone()
        if not settings or not verify_secret(payload.pin, settings["pin_hash"]):
            recent_fails.append(now_ts)
            _LOGIN_FAILURES[ip] = recent_fails
            raise HTTPException(status_code=401, detail="PIN incorreto")
        _LOGIN_FAILURES.pop(ip, None)
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO parent_sessions (token, created_at) VALUES (?, ?)", (token, utc_now_iso()))
    return {
        "token": token,
        "parent_name": settings["parent_name"],
        "is_default_pin": payload.pin == "1234",
    }


@app.post("/api/parent/logout")
def parent_logout(token: str = Depends(require_parent)):
    with get_conn() as conn:
        conn.execute("DELETE FROM parent_sessions WHERE token = ?", (token,))
    return {"ok": True}


@app.post("/api/parent/settings/pin")
def change_pin(payload: ChangePinRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        settings = conn.execute("SELECT * FROM parent_settings WHERE id = 1").fetchone()
        if not verify_secret(payload.current_pin, settings["pin_hash"]):
            raise HTTPException(status_code=400, detail="PIN atual incorreto")
        new_name = payload.parent_name.strip() if payload.parent_name else settings["parent_name"]
        conn.execute(
            "UPDATE parent_settings SET pin_hash = ?, emergency_pin = ?, parent_name = ? WHERE id = 1",
            (hash_secret(payload.new_pin), payload.new_pin, new_name),
        )
    return {"ok": True, "parent_name": new_name}


# -------------------- Parent: Children Management --------------------

@app.get("/api/parent/dashboard")
def parent_dashboard(_=Depends(require_parent)):
    cleanup_old_uploads(3)
    with get_conn() as conn:
        expire_stale_reservations(conn)
        expire_scheduled_punishments(conn)
        settings = conn.execute(
            "SELECT parent_name, emergency_pin, monthly_min_hours, monthly_max_hours FROM parent_settings WHERE id = 1"
        ).fetchone()
        children_rows = conn.execute("SELECT * FROM children ORDER BY id ASC").fetchall()
        child_names = {r["id"]: r["name"] for r in children_rows}
        # Ideias #5 e #6: tarefas, estudos e treinos ja realizados somem da tela ativa (continuam no Relatorio/Gerente IA!)
        tasks_rows = conn.execute("SELECT * FROM tasks WHERE is_active = 1 ORDER BY id DESC").fetchall()
        sub_rows = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.reward_minutes AS current_task_reward,
                   t.assignment_mode AS task_assignment_mode, t.proof_type AS task_proof_type,
                   t.require_before_approval AS task_require_before,
                   c.name AS child_name
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            JOIN children c ON c.id = s.child_id
            ORDER BY CASE
                WHEN s.status IN ('before_pending', 'after_pending', 'pending') THEN 0
                WHEN s.status = 'in_progress' THEN 1
                ELSE 2 END,
                s.submitted_at DESC
            LIMIT 80
            """
        ).fetchall()
        log_rows = conn.execute(
            """
            SELECT l.*, c.name AS child_name
            FROM activity_logs l
            JOIN children c ON c.id = l.child_id
            ORDER BY l.id DESC
            LIMIT 60
            """
        ).fetchall()
        ai_row = conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone()
        quiz_rows = conn.execute("SELECT * FROM quizzes WHERE is_active = 1 ORDER BY id DESC").fetchall()
        attempt_rows = conn.execute(
            """
            SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject,
                   q.grade_level AS quiz_grade, q.topic AS quiz_topic,
                   q.difficulty AS quiz_difficulty, q.min_accuracy_pct AS quiz_min_accuracy,
                   c.name AS child_name
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            JOIN children c ON c.id = a.child_id
            ORDER BY CASE WHEN a.status = 'pending_review' THEN 0 ELSE 1 END, a.submitted_at DESC
            LIMIT 60
            """
        ).fetchall()
        library_rows = conn.execute("SELECT * FROM training_library ORDER BY id DESC").fetchall()
        training_rows = conn.execute(
            """
            SELECT tr.*, l.video_filename AS lib_video_filename, l.duration_seconds AS lib_duration_seconds,
                   l.trim_start_sec AS lib_trim_start_sec, l.trim_end_sec AS lib_trim_end_sec
            FROM trainings tr
            JOIN training_library l ON l.id = tr.library_id
            WHERE tr.is_active = 1
            ORDER BY tr.id DESC
            """
        ).fetchall()
        train_sub_rows = conn.execute(
            """
            SELECT ts.*, tr.title AS training_title, tr.goal_text AS training_goal,
                   tr.assignment_mode AS training_mode, c.name AS child_name
            FROM training_submissions ts
            JOIN trainings tr ON tr.id = ts.training_id
            JOIN children c ON c.id = ts.child_id
            ORDER BY CASE WHEN ts.status = 'pending' THEN 0 ELSE 1 END, ts.submitted_at DESC
            LIMIT 60
            """
        ).fetchall()
        writing_rows = conn.execute("SELECT * FROM writing_tasks WHERE is_active = 1 ORDER BY id DESC").fetchall()
        writing_sub_rows = conn.execute(
            """
            SELECT ws.*, wt.theme AS writing_theme, wt.min_lines AS writing_min_lines,
                   wt.mode AS writing_mode, c.name AS child_name
            FROM writing_submissions ws
            JOIN writing_tasks wt ON wt.id = ws.writing_task_id
            JOIN children c ON c.id = ws.child_id
            ORDER BY CASE WHEN ws.status = 'pending' THEN 0 ELSE 1 END, ws.submitted_at DESC
            LIMIT 60
            """
        ).fetchall()
        book_rows = conn.execute("SELECT * FROM books WHERE status != 'completed' ORDER BY id DESC").fetchall()
        book_log_rows = conn.execute(
            """
            SELECT bl.*, b.title AS book_title, b.total_pages AS book_total_pages,
                   b.media_type AS book_media_type, b.qa_bonus_minutes AS book_qa_bonus_minutes,
                   b.verification_questions_json AS book_questions_json, c.name AS child_name
            FROM book_logs bl
            JOIN books b ON b.id = bl.book_id
            JOIN children c ON c.id = bl.child_id
            ORDER BY CASE WHEN bl.status = 'pending' THEN 0 ELSE 1 END, bl.submitted_at DESC
            LIMIT 60
            """
        ).fetchall()
        alert_rows = conn.execute(
            """
            SELECT a.*, c.name AS child_name
            FROM tamper_alerts a
            JOIN children c ON c.id = a.child_id
            ORDER BY a.is_read ASC, a.id DESC
            LIMIT 40
            """
        ).fetchall()

    ser_subs = [serialize_submission(r) for r in sub_rows]
    # Anexa lembrete em tempo real do Gerente IA para o PAI nas submissões pendentes (silencioso para os filhos!)
    with get_conn() as conn:
        tasks_by_id = {r["id"]: r for r in tasks_rows}
        for s in ser_subs:
            if s["status"] in ("before_pending", "after_pending", "pending") and s["task_id"] in tasks_by_id:
                s["manager_balance"] = compute_house_task_balance(conn, tasks_by_id[s["task_id"]], s["child_id"])
    ser_attempts = [serialize_quiz_attempt(r) for r in attempt_rows]
    ser_train_subs = [serialize_training_submission(r) for r in train_sub_rows]
    ser_write_subs = [serialize_writing_submission(r) for r in writing_sub_rows]
    ser_book_logs = [serialize_book_log(r) for r in book_log_rows]

    # Fila única "Esperando sua Aprovação" direto para a Tela Inicial
    pending_queue = []
    for s in ser_subs:
        if s["status"] == "before_pending":
            pending_queue.append({"kind": "task_before", "id": s["id"], "child_name": s["child_name"], "title": f"ANTES: {s['task_title']}", "minutes": s["requested_minutes"], "submitted_at": s["submitted_at"]})
        elif s["status"] in ("after_pending", "pending"):
            pending_queue.append({"kind": "task_after", "id": s["id"], "child_name": s["child_name"], "title": s["task_title"], "minutes": s.get("approved_minutes_before") or s["requested_minutes"], "submitted_at": s["submitted_at"]})
    for a in ser_attempts:
        if a["status"] == "pending_review":
            pending_queue.append({"kind": "quiz", "id": a["id"], "child_name": a["child_name"], "title": f"{a['quiz_title']} ({round(a['accuracy_pct'])}% acerto)", "minutes": a["requested_minutes"], "submitted_at": a["submitted_at"]})
    for ts in ser_train_subs:
        if ts["status"] == "pending":
            pending_queue.append({"kind": "training", "id": ts["id"], "child_name": ts["child_name"], "title": f"Treino: {ts['training_title']}", "minutes": ts["requested_minutes"], "submitted_at": ts["submitted_at"]})
    for ws in ser_write_subs:
        if ws["status"] == "pending":
            pending_queue.append({"kind": "writing", "id": ws["id"], "child_name": ws["child_name"], "title": f"Escrita: {ws['writing_theme']}", "minutes": ws["requested_minutes"], "submitted_at": ws["submitted_at"]})
    for bl in ser_book_logs:
        if bl["status"] == "pending":
            if bl.get("book_media_type") == "movie":
                lbl = "🎬 Filme concluído"
            else:
                lbl = "📖 Livro concluído" if bl["entry_type"] == "final_summary" else f"📖 Leitura pág. {bl['to_page']}"
            pending_queue.append({"kind": "book_log", "id": bl["id"], "child_name": bl["child_name"], "title": f"{lbl}: {bl['book_title']}", "minutes": bl["requested_minutes"], "submitted_at": bl["submitted_at"]})
    pending_queue.sort(key=lambda item: item["submitted_at"], reverse=True)

    return {
        "parent_name": settings["parent_name"],
        "emergency_pin": settings["emergency_pin"],
        "monthly_goal_hours": {"min": settings["monthly_min_hours"], "max": settings["monthly_max_hours"]},
        "children": [serialize_child(r) for r in children_rows],
        "tasks": [serialize_task(r, child_names) for r in tasks_rows],
        "submissions": ser_subs,
        "logs": [dict(r) for r in log_rows],
        "ai_settings": serialize_ai_settings_public(ai_row) if ai_row else {},
        "quizzes": [serialize_quiz(r, include_answers=True, child_names=child_names) for r in quiz_rows],
        "quiz_attempts": ser_attempts,
        "training_library": [serialize_library_item(r) for r in library_rows],
        "trainings": [serialize_training(r, child_names) for r in training_rows],
        "training_submissions": ser_train_subs,
        "writing_tasks": [serialize_writing_task(r, child_names) for r in writing_rows],
        "writing_submissions": ser_write_subs,
        "books": [serialize_book(r, child_names) for r in book_rows],
        "book_logs": ser_book_logs,
        "tamper_alerts": [dict(r, is_read=bool(r["is_read"])) for r in alert_rows],
        "pending_queue": pending_queue,
    }


@app.post("/api/parent/children")
def create_child(payload: CreateChildRequest, _=Depends(require_parent)):
    now = utc_now_iso()
    with get_conn() as conn:
        code = generate_pair_code()
        while conn.execute("SELECT 1 FROM children WHERE pair_code = ?", (code,)).fetchone():
            code = generate_pair_code()
        cur = conn.execute(
            """
            INSERT INTO children (name, pair_code, remaining_seconds, daily_base_minutes, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (payload.name.strip(), code, payload.initial_minutes * 60, payload.daily_base_minutes, now),
        )
        child_id = cur.lastrowid

        # Tarefas domésticas exemplo (apenas afazeres de casa — NADA de estudo aqui)
        starter_tasks = [
            ("Arrumar a cama e o quarto", "Organizar cama, roupas e chão do quarto", 20, "single", "photo", 1, "daily"),
            ("Guardar sapatos e mochila", "Deixar tudo no lugar certo", 15, "single", "photo", 0, "daily"),
        ]
        for title, desc, mins, mode, ptype, req_before, rrule in starter_tasks:
            conn.execute(
                """
                INSERT INTO tasks (
                    child_id, assignment_mode, title, description, reward_minutes,
                    proof_type, require_photo, require_before_approval,
                    repeat_rule, is_repeatable, is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
                """,
                (child_id, mode, title, desc, mins, ptype, 1 if ptype == "photo" else 0, req_before, rrule, now, now),
            )

        # Se for o primeiro filho criado, já cria 2 tarefas da casa/dupla de exemplo
        total_children = conn.execute("SELECT COUNT(*) AS cnt FROM children").fetchone()["cnt"]
        if total_children == 1:
            house_starters = [
                ("Lavar a louça", "Deixar pia e louças limpas e secas", 30, "house", "photo", 1, "daily"),
                ("Limpar o quintal / área juntos", "Varrer e recolher tudo em dupla", 40, "duo", "video", 1, "once"),
            ]
            for title, desc, mins, mode, ptype, req_before, rrule in house_starters:
                conn.execute(
                    """
                    INSERT INTO tasks (
                        child_id, assignment_mode, title, description, reward_minutes,
                        proof_type, require_photo, require_before_approval,
                        repeat_rule, is_repeatable, is_active, created_at, updated_at
                    )
                    VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (mode, title, desc, mins, ptype, 1 if ptype == "photo" else 0, req_before, rrule, 0 if rrule == "once" else 1, now, now),
                )

        log_event(conn, child_id, "child_created", payload.initial_minutes * 60, f"Perfil criado com {payload.initial_minutes} min")
        child = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return serialize_child(child)


@app.delete("/api/parent/children/{child_id}")
def delete_child(child_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        res = conn.execute("DELETE FROM children WHERE id = ?", (child_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Filho não encontrado")
    return {"ok": True}


@app.post("/api/parent/children/{child_id}/regenerate-code")
def regenerate_pair_code(child_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        child = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Filho não encontrado")
        code = generate_pair_code()
        while conn.execute("SELECT 1 FROM children WHERE pair_code = ?", (code,)).fetchone():
            code = generate_pair_code()
        conn.execute("UPDATE children SET pair_code = ?, device_token = NULL WHERE id = ?", (code, child_id))
        updated = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return serialize_child(updated)


@app.post("/api/parent/children/{child_id}/time")
def adjust_child_time(child_id: int, payload: AdjustTimeRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        child = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Filho não encontrado")
        current_sec = child["remaining_seconds"]
        if payload.set_minutes is not None:
            new_sec = max(0, payload.set_minutes * 60)
            delta_sec = new_sec - current_sec
        elif payload.delta_minutes is not None:
            new_sec = max(0, current_sec + payload.delta_minutes * 60)
            delta_sec = new_sec - current_sec
        else:
            raise HTTPException(status_code=400, detail="Informe delta_minutes ou set_minutes")

        now = utc_now_iso()
        delta_min_signed = int(round(delta_sec / 60))
        reason_clean = payload.reason.strip() or ("Tempo ajustado pelo responsável")
        conn.execute(
            """
            UPDATE children
            SET remaining_seconds = ?,
                last_time_change_delta_min = ?,
                last_time_change_reason = ?,
                last_time_change_at = ?
            WHERE id = ?
            """,
            (new_sec, delta_min_signed, reason_clean, now, child_id),
        )
        log_event(conn, child_id, "time_adjusted", delta_sec, reason_clean)
        updated = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return serialize_child(updated)


@app.post("/api/parent/children/punishment-all")
def set_punishment_all(payload: PunishmentRequest, _=Depends(require_parent)):
    """Bloqueia ou libera TODOS os filhos de uma vez (1 toque na Tela Inicial)."""
    until_iso = None
    if payload.is_punished and payload.duration_minutes:
        until_iso = (datetime.now(timezone.utc) + timedelta(minutes=payload.duration_minutes)).isoformat()
    reason = payload.reason.strip() if payload.is_punished else ""
    with get_conn() as conn:
        kids = conn.execute("SELECT id FROM children").fetchall()
        for k in kids:
            conn.execute(
                "UPDATE children SET is_punished = ?, punishment_reason = ?, punishment_until = ? WHERE id = ?",
                (1 if payload.is_punished else 0, reason, until_iso, k["id"]),
            )
            ev = "punishment_on" if payload.is_punished else "punishment_off"
            det = f"Bloqueio geral (todos): {reason or 'Castigo'}" if payload.is_punished else "Liberação geral (todos)"
            log_event(conn, k["id"], ev, 0, det)
        rows = conn.execute("SELECT * FROM children ORDER BY id ASC").fetchall()
    return {"children": [serialize_child(r) for r in rows]}


@app.post("/api/parent/children/{child_id}/punishment")
def set_punishment(child_id: int, payload: PunishmentRequest, _=Depends(require_parent)):
    until_iso = None
    if payload.is_punished and payload.duration_minutes:
        until_iso = (datetime.now(timezone.utc) + timedelta(minutes=payload.duration_minutes)).isoformat()
    with get_conn() as conn:
        child = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Filho não encontrado")
        reason = payload.reason.strip() if payload.is_punished else ""
        conn.execute(
            "UPDATE children SET is_punished = ?, punishment_reason = ?, punishment_until = ? WHERE id = ?",
            (1 if payload.is_punished else 0, reason, until_iso, child_id),
        )
        event = "punishment_on" if payload.is_punished else "punishment_off"
        extra = f" ({payload.duration_minutes} min)" if payload.duration_minutes and payload.is_punished else ""
        details = f"Castigo ativado{extra}: {reason or 'Bloqueio geral'}" if payload.is_punished else "Castigo encerrado"
        log_event(conn, child_id, event, 0, details)
        updated = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return serialize_child(updated)


@app.put("/api/parent/children/{child_id}/controls")
def update_controls(child_id: int, payload: UpdateControlsRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        child = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Filho não encontrado")

        fields = []
        values = []
        mapping = {
            "block_adult_sites": lambda v: 1 if v else 0,
            "block_youtube_18": lambda v: 1 if v else 0,
            "block_youtube_shorts": lambda v: 1 if v else 0,
            "block_short_videos_extra": lambda v: 1 if v else 0,
            "block_safesearch": lambda v: 1 if v else 0,
            "block_incognito_browsers": lambda v: 1 if v else 0,
            "custom_blocked_domains": lambda v: v.strip(),
            "allowed_packages": lambda v: v.strip(),
            "daily_base_minutes": lambda v: int(v),
        }
        data = payload.model_dump(exclude_none=True)
        for key, value in data.items():
            fields.append(f"{key} = ?")
            values.append(mapping[key](value))

        if fields:
            values.append(child_id)
            conn.execute(f"UPDATE children SET {', '.join(fields)} WHERE id = ?", values)
            log_event(conn, child_id, "controls_updated", 0, "Filtros de bloqueio atualizados")

        updated = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return serialize_child(updated)


# -------------------- Parent: Domestic Tasks & Submissions --------------------

@app.post("/api/parent/tasks")
def create_task(payload: TaskCreateRequest, _=Depends(require_parent)):
    now = utc_now_iso()
    mode = payload.assignment_mode
    child_id = payload.child_id if mode == "single" else None

    if payload.proof_type is not None:
        proof_type = payload.proof_type
    elif payload.require_photo is not None:
        proof_type = "photo" if payload.require_photo else "none"
    else:
        proof_type = "photo"

    if payload.repeat_rule is not None:
        repeat_rule = payload.repeat_rule
    elif payload.is_repeatable is not None:
        repeat_rule = "daily" if payload.is_repeatable else "once"
    else:
        repeat_rule = "once"  # Ideia #4: padrao avulso!

    is_repeatable = 0 if repeat_rule == "once" else 1
    req_before = 1 if (payload.require_before_approval and proof_type != "none") else 0

    with get_conn() as conn:
        if mode == "single":
            if child_id is None:
                raise HTTPException(status_code=400, detail="Informe o filho para tarefas individuais")
            child = conn.execute("SELECT id FROM children WHERE id = ?", (child_id,)).fetchone()
            if not child:
                raise HTTPException(status_code=404, detail="Filho não encontrado")

        cur = conn.execute(
            """
            INSERT INTO tasks (
                child_id, assignment_mode, title, description, reward_minutes,
                proof_type, require_photo, require_before_approval,
                repeat_rule, repeat_days, is_repeatable, is_active,
                reservation_timeout_minutes, before_photo_instructions, after_photo_instructions,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
            """,
            (
                child_id,
                mode,
                payload.title.strip(),
                payload.description.strip(),
                payload.reward_minutes,
                proof_type,
                1 if proof_type == "photo" else 0,
                req_before,
                repeat_rule,
                payload.repeat_days.strip(),
                is_repeatable,
                payload.reservation_timeout_minutes,
                payload.before_photo_instructions.strip(),
                payload.after_photo_instructions.strip(),
                now,
                now,
            ),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        task = conn.execute("SELECT * FROM tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
    return serialize_task(task, names)


@app.put("/api/parent/tasks/{task_id}")
def update_task(task_id: int, payload: TaskUpdateRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        existing = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")
        data = payload.model_dump(exclude_none=True)

        if "proof_type" in data:
            data["require_photo"] = data["proof_type"] == "photo"
        elif "require_photo" in data:
            data["proof_type"] = "photo" if data["require_photo"] else "none"

        if "repeat_rule" in data:
            data["is_repeatable"] = data["repeat_rule"] != "once"
        elif "is_repeatable" in data:
            data["repeat_rule"] = "daily" if data["is_repeatable"] else "once"

        if data.get("assignment_mode") in ("house", "duo"):
            data["child_id"] = None

        fields, values = [], []
        for key, value in data.items():
            if key in ("require_photo", "require_before_approval", "is_repeatable", "is_active"):
                value = 1 if value else 0
            elif isinstance(value, str):
                value = value.strip()
            fields.append(f"{key} = ?")
            values.append(value)
        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(task_id)
        conn.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?", values)
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return serialize_task(updated, names)


@app.post("/api/parent/tasks/{task_id}/duplicate")
def duplicate_task(task_id: int, payload: DuplicateTaskRequest = DuplicateTaskRequest(), _=Depends(require_parent)):
    now = utc_now_iso()
    with get_conn() as conn:
        orig = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not orig:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")

        mode = payload.assignment_mode or orig["assignment_mode"]
        if mode == "single":
            target_child = payload.target_child_id if payload.target_child_id is not None else orig["child_id"]
            if target_child is None:
                raise HTTPException(status_code=400, detail="Selecione o filho para duplicar como tarefa individual")
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (target_child,)).fetchone():
                raise HTTPException(status_code=404, detail="Filho destino não encontrado")
        else:
            target_child = None

        title = (payload.new_title or "").strip() or orig["title"]
        cur = conn.execute(
            """
            INSERT INTO tasks (
                child_id, assignment_mode, title, description, reward_minutes,
                proof_type, require_photo, require_before_approval,
                repeat_rule, repeat_days, is_repeatable, is_active,
                reservation_timeout_minutes, before_photo_instructions, after_photo_instructions,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
            """,
            (
                target_child,
                mode,
                title,
                orig["description"],
                orig["reward_minutes"],
                orig["proof_type"],
                orig["require_photo"],
                orig["require_before_approval"],
                orig["repeat_rule"],
                orig["repeat_days"],
                orig["is_repeatable"],
                orig["reservation_timeout_minutes"],
                orig["before_photo_instructions"] if "before_photo_instructions" in orig.keys() else "",
                orig["after_photo_instructions"] if "after_photo_instructions" in orig.keys() else "",
                now,
                now,
            ),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        created = conn.execute("SELECT * FROM tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
    return serialize_task(created, names)


@app.post("/api/parent/tasks/{task_id}/release-reservation")
def parent_release_reservation(task_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        task = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not task:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")
        conn.execute(
            "UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL, updated_at = ? WHERE id = ?",
            (utc_now_iso(), task_id),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return serialize_task(updated, names)


@app.post("/api/parent/tasks/{task_id}/override-balance")
def parent_override_task_balance(task_id: int, payload: OverrideBalanceRequest = OverrideBalanceRequest(), _=Depends(require_parent)):
    """Libera exceção temporária na regra de revezamento (ex: quando o outro irmão está doente/viajando)."""
    until_iso = (datetime.now(timezone.utc) + timedelta(hours=payload.hours)).isoformat()
    with get_conn() as conn:
        if not conn.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")
        conn.execute(
            "UPDATE tasks SET balance_override_until = ?, updated_at = ? WHERE id = ?",
            (until_iso, utc_now_iso(), task_id),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return serialize_task(updated, names)


@app.put("/api/parent/settings/monthly-goal")
def update_monthly_goal(payload: MonthlyGoalRequest, _=Depends(require_parent)):
    if payload.max_hours < payload.min_hours:
        raise HTTPException(status_code=400, detail="O máximo de horas deve ser maior ou igual ao mínimo")
    with get_conn() as conn:
        conn.execute(
            "UPDATE parent_settings SET monthly_min_hours = ?, monthly_max_hours = ? WHERE id = 1",
            (payload.min_hours, payload.max_hours),
        )
    return {"min_hours": payload.min_hours, "max_hours": payload.max_hours}


@app.get("/api/parent/manager/study-advice")
def api_manager_study_advice(
    child_id: int,
    subject: str,
    topic: str = "",
    base_minutes: int = 30,
    _=Depends(require_parent),
):
    """Aviso em tempo real do Gerente IA na hora que o pai está criando uma atividade de Estudo."""
    with get_conn() as conn:
        if not conn.execute("SELECT 1 FROM children WHERE id = ?", (child_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Filho não encontrado")
        return get_study_advisor_hint(conn, child_id, subject, topic, base_minutes)


@app.get("/api/parent/manager/task-balance")
def api_manager_task_balance(task_id: int, child_id: int, _=Depends(require_parent)):
    """Consulta de equilíbrio/escada proporcional da tarefa para o pai (silencioso para os filhos)."""
    with get_conn() as conn:
        task = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not task:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")
        return compute_house_task_balance(conn, task, child_id)


@app.get("/api/parent/manager/task-history-hint")
def api_manager_task_history_hint(title: str, base_minutes: int = 30, _=Depends(require_parent)):
    """Ideia #7: lembra ao pai quantas vezes cada filho ja fez uma tarefa parecida ao criar nova tarefa."""
    with get_conn() as conn:
        return get_task_history_hint(conn, title, base_minutes)


@app.get("/api/parent/reports")
def api_parent_reports(period: str = "30d", _=Depends(require_parent)):
    if period not in ("7d", "30d", "all"):
        raise HTTPException(status_code=400, detail="Período inválido (use 7d, 30d ou all)")
    with get_conn() as conn:
        return build_full_report(conn, period=period)


@app.get("/api/parent/reports/export.csv")
def api_parent_export_csv(period: str = "30d", _=Depends(require_parent)):
    if period not in ("7d", "30d", "all"):
        raise HTTPException(status_code=400, detail="Período inválido")
    with get_conn() as conn:
        report = build_full_report(conn, period=period)
    csv_text = export_report_csv(report)
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="relatorio-guardiao-{period}.csv"'},
    )


@app.post("/api/parent/ai/suggest-tasks")
def api_suggest_domestic_tasks(payload: SuggestTasksRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
    suggestions, used = suggest_domestic_tasks_with_ai(ai_settings, payload.context_hint, payload.count)
    return {"suggestions": suggestions, "provider_used": used}


@app.post("/api/parent/ai/parse-voice-task")
def api_parse_voice_task(payload: ParseVoiceTaskRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
        child_rows = conn.execute("SELECT id, name FROM children ORDER BY id ASC").fetchall()
    parsed = parse_voice_task_text(ai_settings, payload.transcript, [r["name"] for r in child_rows])
    matched_id = None
    if parsed.get("target_child_name"):
        low = parsed["target_child_name"].lower()
        for r in child_rows:
            if r["name"].lower() == low or low in r["name"].lower():
                matched_id = r["id"]
                break
    parsed["matched_child_id"] = matched_id
    return parsed


@app.delete("/api/parent/tasks/{task_id}")
def delete_task(task_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        res = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")
    return {"ok": True}


@app.post("/api/parent/submissions/{submission_id}/review-before")
async def review_submission_before(
    submission_id: int,
    action: str = Form(...),  # approve | reject
    approved_minutes: Optional[int] = Form(default=None),
    feedback: str = Form(default=""),
    audio: Optional[UploadFile] = File(default=None),
    _=Depends(require_parent),
):
    if action not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="Ação inválida (use approve ou reject)")
    now = utc_now_iso()
    audio_file = None
    if audio is not None:
        audio_file, _ = await save_uploaded_media(audio, f"parent_before_{submission_id}", "audio")

    with get_conn() as conn:
        sub = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.assignment_mode AS task_mode
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.id = ?
            """,
            (submission_id,),
        ).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Solicitação do ANTES não encontrada")
        if sub["status"] != "before_pending":
            raise HTTPException(status_code=400, detail="Este ANTES já foi avaliado")

        if action == "approve":
            mins = approved_minutes if approved_minutes is not None else sub["requested_minutes"]
            conn.execute(
                """
                UPDATE task_submissions
                SET status = 'in_progress', approved_minutes_before = ?, requested_minutes = ?,
                    parent_feedback = ?, parent_audio_filename = COALESCE(?, parent_audio_filename),
                    before_reviewed_at = ?
                WHERE id = ?
                """,
                (mins, mins, feedback.strip(), audio_file, now, submission_id),
            )
            log_event(
                conn,
                sub["child_id"],
                "task_before_approved",
                0,
                f"ANTES liberado: {sub['task_title']} ({mins} min combinados)",
            )
        else:
            conn.execute(
                """
                UPDATE task_submissions
                SET status = 'before_rejected', awarded_minutes = 0,
                    parent_feedback = ?, parent_audio_filename = COALESCE(?, parent_audio_filename),
                    before_reviewed_at = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (feedback.strip() or "Não precisa fazer esta tarefa agora.", audio_file, now, now, submission_id),
            )
            if sub["task_mode"] == "house":
                conn.execute(
                    "UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL WHERE id = ? AND reserved_by_child_id = ?",
                    (sub["task_id"], sub["child_id"]),
                )
            purge_submission_media(conn, sub, keep_before=False, keep_audio=True)
            log_event(
                conn,
                sub["child_id"],
                "task_before_rejected",
                0,
                f"ANTES recusado (não precisa agora): {sub['task_title']}",
            )

        updated = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.reward_minutes AS current_task_reward, c.name AS child_name
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            JOIN children c ON c.id = s.child_id
            WHERE s.id = ?
            """,
            (submission_id,),
        ).fetchone()
    return serialize_submission(updated)


def _apply_after_review(conn, sub, action: str, awarded_minutes: Optional[int], feedback: str, audio_file: Optional[str]):
    now = utc_now_iso()
    if action == "approve":
        base_mins = sub["approved_minutes_before"] if sub["approved_minutes_before"] is not None else sub["requested_minutes"]
        minutes = awarded_minutes if awarded_minutes is not None else base_mins
        conn.execute(
            """
            UPDATE task_submissions
            SET status = 'approved', awarded_minutes = ?, parent_feedback = ?,
                parent_audio_filename = COALESCE(?, parent_audio_filename), reviewed_at = ?
            WHERE id = ?
            """,
            (minutes, feedback.strip(), audio_file, now, sub["id"]),
        )
        # Se for Tarefa em Dupla ('duo'), credita para TODOS os filhos cadastrados (ex: os 2 irmãos)
        if sub["task_mode"] == "duo" or sub["is_duo"]:
            all_kids = conn.execute("SELECT id, name FROM children").fetchall()
            for kid in all_kids:
                conn.execute(
                    "UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?",
                    (minutes * 60, kid["id"]),
                )
                log_event(
                    conn,
                    kid["id"],
                    "task_approved_duo",
                    minutes * 60,
                    f"Tarefa em dupla aprovada: {sub['task_title']} (+{minutes} min)",
                )
        else:
            conn.execute(
                "UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?",
                (minutes * 60, sub["child_id"]),
            )
            log_event(
                conn,
                sub["child_id"],
                "task_approved",
                minutes * 60,
                f"Tarefa aprovada: {sub['task_title']} (+{minutes} min)",
            )

        if sub["task_mode"] == "house":
            conn.execute(
                "UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL WHERE id = ?",
                (sub["task_id"],),
            )
        if not sub["task_repeatable"]:
            conn.execute("UPDATE tasks SET is_active = 0, updated_at = ? WHERE id = ?", (now, sub["task_id"]))
        # Economia de memória: apaga fotos e vídeos do Antes/Depois imediatamente após aprovar
        purge_submission_media(conn, sub, keep_before=False, keep_audio=True)
    elif action in ("reject_redo", "reject"):
        # Mesmo filho precisa refazer e mandar novo DEPOIS (mantém a foto do ANTES para comparar depois)
        conn.execute(
            """
            UPDATE task_submissions
            SET status = 'rejected_redo', awarded_minutes = 0, parent_feedback = ?,
                parent_audio_filename = COALESCE(?, parent_audio_filename), reviewed_at = ?
            WHERE id = ?
            """,
            (feedback.strip() or "Refaça com mais capricho e envie novamente.", audio_file, now, sub["id"]),
        )
        purge_submission_media(conn, sub, keep_before=True, keep_audio=True)
        log_event(
            conn,
            sub["child_id"],
            "task_rejected_redo",
            0,
            f"Recusada (mesmo filho refaz): {sub['task_title']}",
        )
    else:  # reject_cancel
        # Cancela a tarefa e devolve/solta a reserva para o irmão poder pegar
        conn.execute(
            """
            UPDATE task_submissions
            SET status = 'rejected_cancelled', awarded_minutes = 0, parent_feedback = ?,
                parent_audio_filename = COALESCE(?, parent_audio_filename), reviewed_at = ?
            WHERE id = ?
            """,
            (feedback.strip() or "Tarefa cancelada.", audio_file, now, sub["id"]),
        )
        if sub["task_mode"] == "house":
            conn.execute(
                "UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL WHERE id = ? AND reserved_by_child_id = ?",
                (sub["task_id"], sub["child_id"]),
            )
        purge_submission_media(conn, sub, keep_before=False, keep_audio=True)
        log_event(
            conn,
            sub["child_id"],
            "task_rejected_cancelled",
            0,
            f"Recusada e cancelada: {sub['task_title']}",
        )


@app.post("/api/parent/submissions/{submission_id}/review")
def review_submission(submission_id: int, payload: ReviewSubmissionRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        sub = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.is_repeatable AS task_repeatable, t.assignment_mode AS task_mode
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.id = ?
            """,
            (submission_id,),
        ).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Prova não encontrada")
        if sub["status"] not in ("after_pending", "pending"):
            raise HTTPException(status_code=400, detail="Esta prova já foi avaliada ou ainda aguarda o DEPOIS")
        _apply_after_review(conn, sub, payload.action, payload.awarded_minutes, payload.feedback, None)
        updated = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.reward_minutes AS current_task_reward, c.name AS child_name
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            JOIN children c ON c.id = s.child_id
            WHERE s.id = ?
            """,
            (submission_id,),
        ).fetchone()
    return serialize_submission(updated)


@app.post("/api/parent/submissions/{submission_id}/review-after")
async def review_submission_after_multipart(
    submission_id: int,
    action: str = Form(...),  # approve | reject_redo | reject_cancel
    awarded_minutes: Optional[int] = Form(default=None),
    feedback: str = Form(default=""),
    audio: Optional[UploadFile] = File(default=None),
    _=Depends(require_parent),
):
    if action not in ("approve", "reject_redo", "reject_cancel", "reject"):
        raise HTTPException(status_code=400, detail="Ação inválida")
    audio_file = None
    if audio is not None:
        audio_file, _ = await save_uploaded_media(audio, f"parent_after_{submission_id}", "audio")
    with get_conn() as conn:
        sub = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.is_repeatable AS task_repeatable, t.assignment_mode AS task_mode
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.id = ?
            """,
            (submission_id,),
        ).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Prova não encontrada")
        if sub["status"] not in ("after_pending", "pending"):
            raise HTTPException(status_code=400, detail="Esta prova já foi avaliada ou aguarda o DEPOIS")
        _apply_after_review(conn, sub, action, awarded_minutes, feedback, audio_file)
        updated = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.reward_minutes AS current_task_reward, c.name AS child_name
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            JOIN children c ON c.id = s.child_id
            WHERE s.id = ?
            """,
            (submission_id,),
        ).fetchone()
    return serialize_submission(updated)


# -------------------- Parent: AI Agent & Quizzes --------------------

@app.get("/api/parent/ai/settings")
def get_ai_settings(_=Depends(require_parent)):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone()
    pub = serialize_ai_settings_public(row)
    pub["ollama_models"] = list_ollama_models(row["ollama_url"])
    return pub


@app.put("/api/parent/ai/settings")
def update_ai_settings(payload: AiSettingsUpdateRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        current = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
        new_gemini_key = current["gemini_api_key"]
        if payload.gemini_api_key is not None and payload.gemini_api_key.strip():
            new_gemini_key = payload.gemini_api_key.strip()
        new_openai_key = current["openai_api_key"]
        if payload.openai_api_key is not None and payload.openai_api_key.strip():
            new_openai_key = payload.openai_api_key.strip()

        conn.execute(
            """
            UPDATE ai_settings
            SET provider = ?,
                gemini_api_key = ?,
                gemini_model = ?,
                ollama_url = ?,
                ollama_model = ?,
                openai_base_url = ?,
                openai_api_key = ?,
                openai_model = ?,
                updated_at = ?
            WHERE id = 1
            """,
            (
                payload.provider,
                new_gemini_key,
                (payload.gemini_model or current["gemini_model"]).strip(),
                (payload.ollama_url or current["ollama_url"]).strip(),
                (payload.ollama_model or current["ollama_model"]).strip(),
                (payload.openai_base_url or current["openai_base_url"]).strip(),
                new_openai_key,
                (payload.openai_model or current["openai_model"]).strip(),
                utc_now_iso(),
            ),
        )
        updated = conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone()
    pub = serialize_ai_settings_public(updated)
    pub["ollama_models"] = list_ollama_models(updated["ollama_url"])
    return pub


@app.post("/api/parent/ai/test")
def api_test_ai(_=Depends(require_parent)):
    with get_conn() as conn:
        settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
    return test_ai_connection(settings)


@app.post("/api/parent/ai/generate-quiz")
def api_generate_quiz(payload: GenerateQuizRequest, _=Depends(require_parent)):
    target_ids = list(dict.fromkeys(payload.child_ids or ([payload.child_id] if payload.child_id is not None else [])))
    if not target_ids:
        raise HTTPException(status_code=400, detail="Selecione ao menos um filho")

    with get_conn() as conn:
        for cid in target_ids:
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (cid,)).fetchone():
                raise HTTPException(status_code=404, detail=f"Filho {cid} não encontrado")
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())

    created_quizzes = []
    avoid_prompts: list[str] = []
    now = utc_now_iso()

    for cid in target_ids:
        questions, reading_passage, used_provider = generate_quiz_with_ai(
            settings=ai_settings,
            subject=payload.subject.strip(),
            grade_level=payload.grade_level.strip(),
            topic=payload.topic.strip(),
            question_count=payload.question_count,
            question_format=payload.question_format,
            difficulty=payload.difficulty,
            include_reading_passage=payload.include_reading_passage,
            avoid_prompts=avoid_prompts if avoid_prompts else None,
        )
        # Acumula os enunciados gerados para o 2º irmão receber questões DIFERENTES (anti-cola!)
        avoid_prompts.extend(q["prompt"] for q in questions)

        title = payload.title.strip() or (
            f"{payload.subject.strip()} ({len(questions)} questões)"
            + (f" — {payload.topic.strip()}" if payload.topic.strip() else f" • {payload.grade_level.strip()}")
        )
        with get_conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO quizzes (
                    child_id, title, subject, grade_level, topic, question_count,
                    question_format, reward_minutes, min_accuracy_pct, questions_json,
                    difficulty, reading_passage, source_photo_used,
                    ai_provider_used, publish_status, is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'draft', 1, ?, ?)
                """,
                (
                    cid,
                    title,
                    payload.subject.strip(),
                    payload.grade_level.strip(),
                    payload.topic.strip(),
                    len(questions),
                    payload.question_format,
                    payload.reward_minutes,
                    payload.min_accuracy_pct,
                    json.dumps(questions, ensure_ascii=False),
                    payload.difficulty,
                    reading_passage,
                    used_provider,
                    now,
                    now,
                ),
            )
            log_event(
                conn,
                cid,
                "quiz_draft_created",
                0,
                f"Rascunho IA ({used_provider}, {payload.difficulty}) criado: {title} (+{payload.reward_minutes} min)",
            )
            names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
            created = conn.execute("SELECT * FROM quizzes WHERE id = ?", (cur.lastrowid,)).fetchone()
            created_quizzes.append(serialize_quiz(created, include_answers=True, child_names=names))

    if len(created_quizzes) == 1:
        return created_quizzes[0]
    return {"quizzes": created_quizzes}


@app.post("/api/parent/ai/generate-quiz-from-photo")
async def api_generate_quiz_from_photo(
    photo: UploadFile = File(...),
    child_ids: str = Form(...),  # ex: "1" ou "1,2"
    subject: str = Form(default="Geral"),
    grade_level: str = Form(default="4º ano"),
    difficulty: str = Form(default="medium"),
    topic: str = Form(default=""),
    question_count: int = Form(default=10),
    question_format: str = Form(default="mixed"),
    reward_minutes: int = Form(default=35),
    _=Depends(require_parent),
):
    """Lê a foto da página do livro/caderno da escola, gera rascunho de questões e descarta a foto (não ocupa memória)."""
    raw_img = await photo.read()
    if len(raw_img) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Foto muito grande (máx 12 MB)")
    mime = photo.content_type or "image/jpeg"

    target_ids = [int(x.strip()) for x in child_ids.split(",") if x.strip().isdigit()]
    if not target_ids:
        raise HTTPException(status_code=400, detail="Informe ao menos um filho")

    with get_conn() as conn:
        for cid in target_ids:
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (cid,)).fetchone():
                raise HTTPException(status_code=404, detail=f"Filho {cid} não encontrado")
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())

    created_quizzes = []
    avoid_prompts: list[str] = []
    now = utc_now_iso()
    q_count = max(3, min(30, question_count))

    for cid in target_ids:
        questions, reading_passage, used_provider = generate_quiz_with_ai(
            settings=ai_settings,
            subject=subject.strip() or "Geral",
            grade_level=grade_level.strip(),
            topic=topic.strip(),
            question_count=q_count,
            question_format=question_format,
            difficulty=difficulty if difficulty in ("easy", "medium", "hard") else "medium",
            include_reading_passage=False,
            avoid_prompts=avoid_prompts if avoid_prompts else None,
            image_bytes=raw_img,
            image_mime=mime,
        )
        avoid_prompts.extend(q["prompt"] for q in questions)
        title = f"{subject.strip()} — Página do livro ({len(questions)} questões)"
        with get_conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO quizzes (
                    child_id, title, subject, grade_level, topic, question_count,
                    question_format, reward_minutes, min_accuracy_pct, questions_json,
                    difficulty, reading_passage, source_photo_used,
                    ai_provider_used, publish_status, is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 70, ?, ?, ?, 1, ?, 'draft', 1, ?, ?)
                """,
                (
                    cid,
                    title,
                    subject.strip(),
                    grade_level.strip(),
                    topic.strip(),
                    len(questions),
                    question_format,
                    reward_minutes,
                    json.dumps(questions, ensure_ascii=False),
                    difficulty,
                    reading_passage,
                    used_provider,
                    now,
                    now,
                ),
            )
            names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
            created = conn.execute("SELECT * FROM quizzes WHERE id = ?", (cur.lastrowid,)).fetchone()
            created_quizzes.append(serialize_quiz(created, include_answers=True, child_names=names))

    return {"quizzes": created_quizzes}


@app.post("/api/parent/quizzes/{quiz_id}/publish")
def api_publish_quiz(quiz_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        quiz = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
        if not quiz:
            raise HTTPException(status_code=404, detail="Atividade não encontrada")
        conn.execute(
            "UPDATE quizzes SET publish_status = 'published', is_active = 1, updated_at = ? WHERE id = ?",
            (utc_now_iso(), quiz_id),
        )
        log_event(conn, quiz["child_id"], "quiz_published", 0, f"Atividade publicada para o filho: {quiz['title']}")
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    return serialize_quiz(updated, include_answers=True, child_names=names)


@app.post("/api/parent/quizzes/{quiz_id}/questions/{question_id}/replace")
def api_replace_quiz_question(quiz_id: int, question_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        quiz = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
        if not quiz:
            raise HTTPException(status_code=404, detail="Atividade não encontrada")
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())

    questions = json.loads(quiz["questions_json"] or "[]")
    target_idx = next((i for i, q in enumerate(questions) if int(q["id"]) == question_id), None)
    if target_idx is None:
        raise HTTPException(status_code=404, detail="Questão não encontrada")

    q_type = questions[target_idx].get("type", "mc")
    existing_prompts = [q.get("prompt", "") for q in questions]
    new_q, _ = regenerate_single_question(
        settings=ai_settings,
        subject=quiz["subject"],
        grade_level=quiz["grade_level"],
        topic=quiz["topic"],
        question_id=question_id,
        question_type=q_type,
        existing_prompts=existing_prompts,
    )
    questions[target_idx] = new_q

    with get_conn() as conn:
        conn.execute(
            "UPDATE quizzes SET questions_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(questions, ensure_ascii=False), utc_now_iso(), quiz_id),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    return serialize_quiz(updated, include_answers=True, child_names=names)


@app.put("/api/parent/quizzes/{quiz_id}/questions/{question_id}")
def api_edit_quiz_question(quiz_id: int, question_id: int, payload: EditQuestionRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        quiz = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
        if not quiz:
            raise HTTPException(status_code=404, detail="Atividade não encontrada")
        questions = json.loads(quiz["questions_json"] or "[]")
        target = next((q for q in questions if int(q["id"]) == question_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Questão não encontrada")

        target["prompt"] = payload.prompt.strip()
        target["correct_answer"] = payload.correct_answer.strip()
        target["explanation"] = payload.explanation.strip() or target.get("explanation", "")
        if payload.options is not None and target.get("type") == "mc":
            target["options"] = payload.options
            letters = ["A", "B", "C", "D"]
            ca = target["correct_answer"].upper()[:1]
            if ca in letters and letters.index(ca) < len(payload.options):
                target["correct_answer"] = ca
                target["correct_display"] = payload.options[letters.index(ca)]
                target["accepted_answers"] = [ca, payload.options[letters.index(ca)]]
        else:
            target["correct_display"] = target["correct_answer"]
            target["accepted_answers"] = [target["correct_answer"]]

        conn.execute(
            "UPDATE quizzes SET questions_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(questions, ensure_ascii=False), utc_now_iso(), quiz_id),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    return serialize_quiz(updated, include_answers=True, child_names=names)


@app.put("/api/parent/quizzes/{quiz_id}")
def api_update_quiz(quiz_id: int, payload: UpdateQuizRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        existing = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Atividade de estudo não encontrada")
        data = payload.model_dump(exclude_none=True)
        if "child_id" in data:
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (data["child_id"],)).fetchone():
                raise HTTPException(status_code=404, detail="Filho não encontrado")
        fields, values = [], []
        for key, value in data.items():
            if key == "is_active":
                value = 1 if value else 0
            elif isinstance(value, str):
                value = value.strip()
            fields.append(f"{key} = ?")
            values.append(value)
        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(quiz_id)
        conn.execute(f"UPDATE quizzes SET {', '.join(fields)} WHERE id = ?", values)
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    return serialize_quiz(updated, include_answers=True, child_names=names)


@app.delete("/api/parent/quizzes/{quiz_id}")
def api_delete_quiz(quiz_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        res = conn.execute("DELETE FROM quizzes WHERE id = ?", (quiz_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Atividade não encontrada")
    return {"ok": True}


@app.post("/api/parent/quiz-attempts/{attempt_id}/review")
def api_review_quiz_attempt(attempt_id: int, payload: ReviewQuizAttemptRequest, _=Depends(require_parent)):
    now = utc_now_iso()
    with get_conn() as conn:
        att = conn.execute(
            """
            SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            WHERE a.id = ?
            """,
            (attempt_id,),
        ).fetchone()
        if not att:
            raise HTTPException(status_code=404, detail="Resultado de prova não encontrado")
        if att["status"] != "pending_review":
            raise HTTPException(status_code=400, detail="Este resultado já foi avaliado")

        if payload.action == "approve":
            minutes = payload.awarded_minutes if payload.awarded_minutes is not None else att["requested_minutes"]
            conn.execute(
                """
                UPDATE quiz_attempts
                SET status = 'approved', awarded_minutes = ?, parent_feedback = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (minutes, payload.feedback.strip(), now, attempt_id),
            )
            conn.execute(
                "UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?",
                (minutes * 60, att["child_id"]),
            )
            log_event(
                conn,
                att["child_id"],
                "quiz_approved",
                minutes * 60,
                f"Atividade IA aprovada: {att['quiz_title']} ({att['accuracy_pct']:.0f}% acerto → +{minutes} min)",
            )
        else:
            conn.execute(
                """
                UPDATE quiz_attempts
                SET status = 'rejected', awarded_minutes = 0, parent_feedback = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (payload.feedback.strip() or "Revise as questões erradas e tente novamente!", now, attempt_id),
            )
            conn.execute("UPDATE quizzes SET is_active = 1, updated_at = ? WHERE id = ?", (now, att["quiz_id"]))
            log_event(
                conn,
                att["child_id"],
                "quiz_rejected",
                0,
                f"Atividade IA devolvida para refazer: {att['quiz_title']} ({att['accuracy_pct']:.0f}% acerto)",
            )

        updated = conn.execute(
            """
            SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject,
                   q.grade_level AS quiz_grade, q.min_accuracy_pct AS quiz_min_accuracy,
                   c.name AS child_name
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            JOIN children c ON c.id = a.child_id
            WHERE a.id = ?
            """,
            (attempt_id,),
        ).fetchone()
    return serialize_quiz_attempt(updated)


# -------------------- Child Device Endpoints --------------------

@app.post("/api/child/pair")
def pair_device(payload: PairDeviceRequest):
    code = payload.pair_code.strip().upper()
    with get_conn() as conn:
        child = conn.execute("SELECT * FROM children WHERE pair_code = ?", (code,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Código de pareamento inválido")
        token = secrets.token_urlsafe(32)
        conn.execute(
            "UPDATE children SET device_token = ?, device_model = ?, last_seen_at = ? WHERE id = ?",
            (token, payload.device_model.strip(), utc_now_iso(), child["id"]),
        )
        log_event(conn, child["id"], "device_paired", 0, f"Celular pareado: {payload.device_model}")
        settings = conn.execute("SELECT emergency_pin FROM parent_settings WHERE id = 1").fetchone()
        updated = conn.execute("SELECT * FROM children WHERE id = ?", (child["id"],)).fetchone()
    return {
        "device_token": token,
        "child": serialize_child(updated),
        "emergency_pin": settings["emergency_pin"],
    }


@app.post("/api/child/heartbeat")
def child_heartbeat(payload: ChildHeartbeatRequest, child: dict = Depends(require_child)):
    now = utc_now_iso()
    with get_conn() as conn:
        expire_scheduled_punishments(conn)
        fresh = conn.execute("SELECT * FROM children WHERE id = ?", (child["id"],)).fetchone()
        new_remaining = max(0, fresh["remaining_seconds"] - payload.consumed_seconds)
        conn.execute(
            """
            UPDATE children
            SET remaining_seconds = ?,
                current_app = ?,
                battery_level = ?,
                is_device_owner = ?,
                accessibility_enabled = ?,
                vpn_enabled = ?,
                last_seen_at = ?
            WHERE id = ?
            """,
            (
                new_remaining,
                payload.current_app.strip(),
                payload.battery_level,
                1 if payload.is_device_owner else 0,
                1 if payload.accessibility_enabled else 0,
                1 if payload.vpn_enabled else 0,
                now,
                child["id"],
            ),
        )
        updated = conn.execute("SELECT * FROM children WHERE id = ?", (child["id"],)).fetchone()
        settings = conn.execute("SELECT emergency_pin FROM parent_settings WHERE id = 1").fetchone()
        pending_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM task_submissions WHERE child_id = ? AND status IN ('before_pending', 'after_pending', 'pending')",
            (child["id"],),
        ).fetchone()["cnt"]
        latest_rel = conn.execute(
            "SELECT * FROM app_releases WHERE app_target = 'child' ORDER BY version_code DESC, id DESC LIMIT 1"
        ).fetchone()

    custom_domains = [
        d.strip().lower()
        for d in updated["custom_blocked_domains"].replace(",", "\n").splitlines()
        if d.strip()
    ]
    allowed_pkgs = [
        p.strip()
        for p in updated["allowed_packages"].replace(",", "\n").splitlines()
        if p.strip()
    ]

    return {
        "child_id": updated["id"],
        "child_name": updated["name"],
        "remaining_seconds": updated["remaining_seconds"],
        "is_punished": bool(updated["is_punished"]),
        "punishment_reason": updated["punishment_reason"],
        "punishment_until": updated["punishment_until"],
        "last_time_change_delta_min": updated["last_time_change_delta_min"],
        "last_time_change_reason": updated["last_time_change_reason"],
        "last_time_change_at": updated["last_time_change_at"],
        "should_lock": bool(updated["is_punished"]) or updated["remaining_seconds"] <= 0,
        "block_adult_sites": bool(updated["block_adult_sites"]),
        "block_youtube_18": bool(updated["block_youtube_18"]),
        "block_youtube_shorts": bool(updated["block_youtube_shorts"]),
        "block_short_videos_extra": bool(updated["block_short_videos_extra"]),
        "block_safesearch": bool(updated["block_safesearch"]),
        "block_incognito_browsers": bool(updated["block_incognito_browsers"]),
        "emergency_packages": ["com.whatsapp", "com.whatsapp.w4b"],
        "custom_blocked_domains": custom_domains,
        "allowed_packages": allowed_pkgs,
        "emergency_pin": settings["emergency_pin"],
        "pending_submissions": pending_count,
        "latest_app_version_code": latest_rel["version_code"] if latest_rel else 1,
        "latest_app_download_url": f"/api/releases/{latest_rel['apk_filename']}" if latest_rel else None,
        "latest_app_sha256": latest_rel["sha256"] if latest_rel else None,
        "server_time": now,
    }


@app.post("/api/parent/alerts/{alert_id}/ack")
def ack_tamper_alert(alert_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        conn.execute("UPDATE tamper_alerts SET is_read = 1 WHERE id = ?", (alert_id,))
    return {"ok": True}


@app.post("/api/child/tamper-alert")
def child_report_tamper_alert(payload: TamperAlertRequest, child: dict = Depends(require_child)):
    now = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO tamper_alerts (child_id, alert_type, message, is_read, created_at) VALUES (?, ?, ?, 0, ?)",
            (child["id"], payload.alert_type.strip(), payload.message.strip(), now),
        )
        log_event(conn, child["id"], "tamper_alert", 0, f"⚠ Alerta anti-burla: {payload.message.strip()}")
        row = conn.execute("SELECT * FROM tamper_alerts WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row, is_read=bool(row["is_read"]))


@app.get("/api/child/tasks")
def child_list_tasks(child: dict = Depends(require_child)):
    with get_conn() as conn:
        expire_stale_reservations(conn)
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        tasks = conn.execute(
            """
            SELECT * FROM tasks
            WHERE is_active = 1
              AND (assignment_mode IN ('house', 'duo') OR child_id = ?)
            ORDER BY id DESC
            """,
            (child["id"],),
        ).fetchall()
        # Oculta silenciosamente Tarefas da Casa travadas para este filho após 3x seguidas sem revezar
        visible_tasks = []
        for t in tasks:
            bal = compute_house_task_balance(conn, t, child["id"])
            if bal["blocked_for_child"]:
                continue
            visible_tasks.append(serialize_task(t, names))
        submissions = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.assignment_mode AS task_assignment_mode
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.child_id = ? OR s.is_duo = 1
            ORDER BY s.submitted_at DESC
            LIMIT 30
            """,
            (child["id"],),
        ).fetchall()
    return {
        "tasks": visible_tasks,
        "submissions": [serialize_submission(s) for s in submissions],
    }


def _reserve_house_task_for_child(conn, task, child_id: int):
    """Reserva exclusiva de Tarefa da Casa, com limite de 1 reserva ativa por filho e trava silenciosa de revezamento."""
    if task["assignment_mode"] != "house":
        return
    bal = compute_house_task_balance(conn, task, child_id)
    if bal["blocked_for_child"]:
        raise HTTPException(status_code=409, detail="Esta tarefa não está disponível no momento.")
    if task["reserved_by_child_id"] == child_id:
        return
    if task["reserved_by_child_id"] is not None:
        raise HTTPException(status_code=409, detail="Seu irmão já pegou esta tarefa!")
    other_reserved = conn.execute(
        """
        SELECT id, title FROM tasks
        WHERE assignment_mode = 'house' AND reserved_by_child_id = ? AND id != ?
        """,
        (child_id, task["id"]),
    ).fetchone()
    if other_reserved:
        raise HTTPException(
            status_code=409,
            detail=f"Você já pegou a tarefa '{other_reserved['title']}'. Termine ou solte ela antes de pegar outra.",
        )
    conn.execute(
        "UPDATE tasks SET reserved_by_child_id = ?, reserved_at = ? WHERE id = ?",
        (child_id, utc_now_iso(), task["id"]),
    )


@app.post("/api/child/tasks/{task_id}/reserve")
def child_reserve_task(task_id: int, child: dict = Depends(require_child)):
    with get_conn() as conn:
        expire_stale_reservations(conn)
        task = conn.execute("SELECT * FROM tasks WHERE id = ? AND is_active = 1", (task_id,)).fetchone()
        if not task or task["assignment_mode"] != "house":
            raise HTTPException(status_code=404, detail="Tarefa da casa não encontrada")
        _reserve_house_task_for_child(conn, task, child["id"])
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return serialize_task(updated, names)


@app.post("/api/child/tasks/{task_id}/unreserve")
def child_unreserve_task(task_id: int, child: dict = Depends(require_child)):
    with get_conn() as conn:
        task = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not task or task["reserved_by_child_id"] != child["id"]:
            raise HTTPException(status_code=400, detail="Esta tarefa não está reservada por você")
        conn.execute("UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL WHERE id = ?", (task_id,))
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return serialize_task(updated, names)


@app.post("/api/child/submissions/{submission_id}/cancel")
def child_cancel_submission(submission_id: int, child: dict = Depends(require_child)):
    """Ideia #1: permite ao filho desistir de uma tarefa mesmo depois de enviar/aprovar a foto do ANTES."""
    now = utc_now_iso()
    with get_conn() as conn:
        sub = conn.execute(
            """
            SELECT s.*, t.title AS task_title, t.assignment_mode AS task_mode
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.id = ? AND s.child_id = ?
            """,
            (submission_id, child["id"]),
        ).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Tarefa em andamento não encontrada")
        if sub["status"] not in ("before_pending", "in_progress", "rejected_redo"):
            raise HTTPException(status_code=400, detail="Não é possível desistir neste estágio")

        conn.execute(
            """
            UPDATE task_submissions
            SET status = 'cancelled_by_child', awarded_minutes = 0,
                parent_feedback = 'Desistiu da tarefa.', reviewed_at = ?
            WHERE id = ?
            """,
            (now, submission_id),
        )
        if sub["task_mode"] == "house":
            conn.execute(
                "UPDATE tasks SET reserved_by_child_id = NULL, reserved_at = NULL, updated_at = ? WHERE id = ? AND reserved_by_child_id = ?",
                (now, sub["task_id"], child["id"]),
            )
        purge_submission_media(conn, sub, keep_before=False, keep_audio=False)
        log_event(conn, child["id"], "task_cancelled_by_child", 0, f"Desistiu da tarefa: {sub['task_title']}")
    return {"ok": True, "submission_id": submission_id, "status": "cancelled_by_child"}


@app.post("/api/child/tasks/{task_id}/submit-before")
async def child_submit_task_before(
    task_id: int,
    note: str = Form(default=""),
    media: Optional[UploadFile] = File(default=None),
    photo: Optional[UploadFile] = File(default=None),
    child: dict = Depends(require_child),
):
    upload = media or photo
    with get_conn() as conn:
        expire_stale_reservations(conn)
        task = conn.execute(
            """
            SELECT * FROM tasks
            WHERE id = ? AND is_active = 1
              AND (assignment_mode IN ('house', 'duo') OR child_id = ?)
            """,
            (task_id, child["id"]),
        ).fetchone()
        if not task:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")
        if task["proof_type"] != "none" and upload is None:
            raise HTTPException(status_code=400, detail="Envie a foto ou vídeo do ANTES para o responsável avaliar")

        _reserve_house_task_for_child(conn, task, child["id"])

        before_file, before_type = None, None
        if upload is not None:
            kind = "video" if task["proof_type"] == "video" else "photo"
            before_file, before_type = await save_uploaded_media(upload, f"before_c{child['id']}_t{task_id}", kind)

        now = utc_now_iso()
        cur = conn.execute(
            """
            INSERT INTO task_submissions (
                task_id, child_id, status, child_note,
                before_media_filename, before_media_type,
                requested_minutes, is_duo, before_submitted_at, submitted_at
            )
            VALUES (?, ?, 'before_pending', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_id,
                child["id"],
                note.strip(),
                before_file,
                before_type,
                task["reward_minutes"],
                1 if task["assignment_mode"] == "duo" else 0,
                now,
                now,
            ),
        )
        log_event(conn, child["id"], "task_before_submitted", 0, f"Enviou foto/vídeo do ANTES: {task['title']}")
        created = conn.execute(
            """
            SELECT s.*, t.title AS task_title
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return serialize_submission(created)


@app.post("/api/child/tasks/{task_id}/submit")
async def child_submit_task(
    task_id: int,
    note: str = Form(default=""),
    submission_id: Optional[int] = Form(default=None),
    media: Optional[UploadFile] = File(default=None),
    photo: Optional[UploadFile] = File(default=None),
    child: dict = Depends(require_child),
):
    upload = media or photo
    with get_conn() as conn:
        expire_stale_reservations(conn)
        task = conn.execute(
            """
            SELECT * FROM tasks
            WHERE id = ? AND is_active = 1
              AND (assignment_mode IN ('house', 'duo') OR child_id = ?)
            """,
            (task_id, child["id"]),
        ).fetchone()
        if not task:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada")

        if task["proof_type"] != "none" and upload is None:
            label = "vídeo curto" if task["proof_type"] == "video" else "foto"
            raise HTTPException(status_code=400, detail=f"Esta tarefa exige {label} de prova")

        _reserve_house_task_for_child(conn, task, child["id"])

        # Procura execução em andamento (ANTES já aprovado) ou devolvida para refazer ('rejected_redo')
        open_sub = None
        if submission_id is not None:
            open_sub = conn.execute(
                "SELECT * FROM task_submissions WHERE id = ? AND task_id = ? AND child_id = ? AND status IN ('in_progress', 'rejected_redo')",
                (submission_id, task_id, child["id"]),
            ).fetchone()
        else:
            open_sub = conn.execute(
                "SELECT * FROM task_submissions WHERE task_id = ? AND child_id = ? AND status IN ('in_progress', 'rejected_redo') ORDER BY id DESC LIMIT 1",
                (task_id, child["id"]),
            ).fetchone()

        if task["require_before_approval"] and open_sub is None:
            raise HTTPException(
                status_code=400,
                detail="Esta tarefa exige aprovação do ANTES primeiro. Envie a foto/vídeo do ANTES e aguarde liberação.",
            )

        after_file, after_type = None, None
        if upload is not None:
            kind = "video" if task["proof_type"] == "video" else "photo"
            after_file, after_type = await save_uploaded_media(upload, f"after_c{child['id']}_t{task_id}", kind)

        now = utc_now_iso()
        if open_sub is not None:
            conn.execute(
                """
                UPDATE task_submissions
                SET status = 'after_pending', child_note = ?,
                    photo_filename = ?, after_media_filename = ?, after_media_type = ?,
                    submitted_at = ?
                WHERE id = ?
                """,
                (note.strip() or open_sub["child_note"], after_file, after_file, after_type, now, open_sub["id"]),
            )
            sub_id = open_sub["id"]
        else:
            cur = conn.execute(
                """
                INSERT INTO task_submissions (
                    task_id, child_id, status, child_note,
                    photo_filename, after_media_filename, after_media_type,
                    requested_minutes, is_duo, submitted_at
                )
                VALUES (?, ?, 'after_pending', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    child["id"],
                    note.strip(),
                    after_file,
                    after_file,
                    after_type,
                    task["reward_minutes"],
                    1 if task["assignment_mode"] == "duo" else 0,
                    now,
                ),
            )
            sub_id = cur.lastrowid

        log_event(conn, child["id"], "task_submitted", 0, f"Enviou prova da tarefa: {task['title']}")
        created = conn.execute(
            """
            SELECT s.*, t.title AS task_title
            FROM task_submissions s
            JOIN tasks t ON t.id = s.task_id
            WHERE s.id = ?
            """,
            (sub_id,),
        ).fetchone()

    return serialize_submission(created)


@app.get("/api/child/quizzes")
def child_list_quizzes(child: dict = Depends(require_child)):
    with get_conn() as conn:
        quizzes = conn.execute(
            "SELECT * FROM quizzes WHERE child_id = ? AND is_active = 1 AND publish_status = 'published' ORDER BY id DESC",
            (child["id"],),
        ).fetchall()
        attempts = conn.execute(
            """
            SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject, q.min_accuracy_pct AS quiz_min_accuracy
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            WHERE a.child_id = ?
            ORDER BY a.submitted_at DESC
            LIMIT 25
            """,
            (child["id"],),
        ).fetchall()
    return {
        "quizzes": [serialize_quiz(q, include_answers=False) for q in quizzes],
        "attempts": [serialize_quiz_attempt(a) for a in attempts],
    }


@app.post("/api/child/quizzes/{quiz_id}/submit")
def child_submit_quiz(quiz_id: int, payload: SubmitQuizAnswersRequest, child: dict = Depends(require_child)):
    with get_conn() as conn:
        quiz = conn.execute(
            "SELECT * FROM quizzes WHERE id = ? AND child_id = ? AND is_active = 1 AND publish_status = 'published'",
            (quiz_id, child["id"]),
        ).fetchone()
        if not quiz:
            raise HTTPException(status_code=404, detail="Atividade de estudo não encontrada")
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())

    questions = json.loads(quiz["questions_json"] or "[]")
    graded = grade_quiz_with_ai(
        settings=ai_settings,
        subject=quiz["subject"],
        grade_level=quiz["grade_level"],
        questions=questions,
        answers_map=payload.answers,
    )

    now = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO quiz_attempts (
                quiz_id, child_id, status, answers_json, grading_json,
                correct_count, total_count, accuracy_pct, ai_summary,
                requested_minutes, ai_grader_used, submitted_at
            )
            VALUES (?, ?, 'pending_review', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                quiz_id,
                child["id"],
                json.dumps(payload.answers, ensure_ascii=False),
                json.dumps(graded["graded_items"], ensure_ascii=False),
                graded["correct_count"],
                graded["total_count"],
                graded["accuracy_pct"],
                graded["ai_summary"],
                quiz["reward_minutes"],
                graded["ai_grader_used"],
                now,
            ),
        )
        # Ideia #5: apos o filho responder o estudo, ele some da lista ativa (continua na fila de aprovacao e no Relatorio!)
        conn.execute("UPDATE quizzes SET is_active = 0, updated_at = ? WHERE id = ?", (now, quiz_id))
        log_event(
            conn,
            child["id"],
            "quiz_submitted",
            0,
            f"Finalizou {quiz['title']}: {graded['correct_count']}/{graded['total_count']} ({graded['accuracy_pct']:.0f}% acerto) — aguardando aprovação",
        )
        created = conn.execute(
            """
            SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject, q.min_accuracy_pct AS quiz_min_accuracy
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            WHERE a.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return serialize_quiz_attempt(created)


def _is_math_subject(subject: str | None) -> bool:
    s = (subject or "").strip().lower()
    return "matemát" in s or "matemat" in s or s == "math"


def _compute_next_math_difficulty(current_diff: str | None, action: str) -> tuple[str, str]:
    cur = (current_diff or "medium").strip().lower()
    if cur not in ("easy", "medium", "hard"):
        cur = "medium"
    if action == "approve":
        nxt = "medium" if cur == "easy" else "hard"
    else:
        nxt = "medium" if cur == "hard" else "easy"
    labels = {"easy": "Fácil", "medium": "Médio", "hard": "Difícil"}
    return nxt, labels[nxt]


def _auto_generate_next_math_quiz(child_id: int, orig_quiz: dict, action: str):
    """
    Ideia #10: Automação adaptativa em Matemática separada por assunto!
    - Pai APROVOU -> sobe nível (Fácil->Médio->Difícil) e publica nova atividade automaticamente.
    - Pai pediu para REFAZER -> reduz nível (Difícil->Médio->Fácil) e publica nova atividade mais acessível.
    """
    try:
        next_diff, next_label = _compute_next_math_difficulty(orig_quiz.get("difficulty"), action)
        with get_conn() as conn:
            ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
        prev_questions = json.loads(orig_quiz.get("questions_json") or "[]")
        avoid_prompts = [q.get("prompt", "") for q in prev_questions if q.get("prompt")]

        subject = orig_quiz.get("subject") or "Matemática"
        grade_level = orig_quiz.get("grade_level") or "4º ano"
        topic = (orig_quiz.get("topic") or "").strip()
        q_count = int(orig_quiz.get("question_count") or 10)
        q_format = orig_quiz.get("question_format") or "mixed"
        reward_mins = int(orig_quiz.get("reward_minutes") or 30)
        min_acc = int(orig_quiz.get("min_accuracy_pct") or 70)

        questions, reading_passage, used_provider = generate_quiz_with_ai(
            settings=ai_settings,
            subject=subject,
            grade_level=grade_level,
            topic=topic,
            question_count=q_count,
            question_format=q_format,
            difficulty=next_diff,
            include_reading_passage=False,
            avoid_prompts=avoid_prompts if avoid_prompts else None,
        )
        title = (
            f"{subject} ({len(questions)} questões • {next_label})"
            + (f" — {topic}" if topic else f" • {grade_level}")
        )
        now = utc_now_iso()
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO quizzes (
                    child_id, title, subject, grade_level, topic, question_count,
                    question_format, reward_minutes, min_accuracy_pct, questions_json,
                    difficulty, reading_passage, source_photo_used,
                    ai_provider_used, publish_status, is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'published', 1, ?, ?)
                """,
                (
                    child_id, title, subject, grade_level, topic, len(questions),
                    q_format, reward_mins, min_acc, json.dumps(questions, ensure_ascii=False),
                    next_diff, reading_passage, used_provider, now, now,
                ),
            )
            verb = "aumentou" if action == "approve" else "reduziu"
            log_event(
                conn,
                child_id,
                "quiz_auto_generated",
                0,
                f"🤖 IA {verb} nível ({next_label}) e criou nova atividade: {title}",
            )
        trigger_immediate_cloud_sync(delay_seconds=3.0)
    except Exception as exc:
        print(f"[auto_math] Falha ao gerar próxima prova automática: {exc}")


@app.post("/api/parent/quiz-attempts/{attempt_id}/review-media")
async def api_review_quiz_attempt_media(
    attempt_id: int,
    background_tasks: BackgroundTasks,
    action: str = Form(...),  # approve | reject
    awarded_minutes: Optional[int] = Form(default=None),
    feedback: str = Form(default=""),
    auto_next_math: bool = Form(default=False),  # Mantido por compatibilidade; Ideia #15 desativou geração automática
    audio: Optional[UploadFile] = File(default=None),
    _=Depends(require_parent),
):
    if action not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="Ação inválida")
    audio_file = None
    if audio is not None:
        audio_file, _ = await save_uploaded_media(audio, f"parent_quiz_{attempt_id}", "audio")
    now = utc_now_iso()
    with get_conn() as conn:
        att = conn.execute(
            "SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject FROM quiz_attempts a JOIN quizzes q ON q.id = a.quiz_id WHERE a.id = ?",
            (attempt_id,),
        ).fetchone()
        if not att:
            raise HTTPException(status_code=404, detail="Resultado não encontrado")
        if att["status"] != "pending_review":
            raise HTTPException(status_code=400, detail="Este resultado já foi avaliado")

        if action == "approve":
            mins = awarded_minutes if awarded_minutes is not None else att["requested_minutes"]
            conn.execute(
                """
                UPDATE quiz_attempts
                SET status = 'approved', awarded_minutes = ?, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename), reviewed_at = ?
                WHERE id = ?
                """,
                (mins, feedback.strip(), audio_file, now, attempt_id),
            )
            conn.execute("UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?", (mins * 60, att["child_id"]))
            log_event(conn, att["child_id"], "quiz_approved", mins * 60, f"Atividade IA aprovada: {att['quiz_title']} (+{mins} min)")
        else:
            conn.execute(
                """
                UPDATE quiz_attempts
                SET status = 'rejected', awarded_minutes = 0, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename), reviewed_at = ?
                WHERE id = ?
                """,
                (feedback.strip() or "Revise com calma e tente novamente!", audio_file, now, attempt_id),
            )
            # Ideia #15: não gera nova atividade automática; ao pedir para refazer, reativa esta atividade
            conn.execute("UPDATE quizzes SET is_active = 1, updated_at = ? WHERE id = ?", (now, att["quiz_id"]))
            log_event(conn, att["child_id"], "quiz_rejected", 0, f"Atividade IA devolvida: {att['quiz_title']}")
        updated = conn.execute(
            """
            SELECT a.*, q.title AS quiz_title, q.subject AS quiz_subject,
                   q.grade_level AS quiz_grade, q.topic AS quiz_topic,
                   q.difficulty AS quiz_difficulty, q.min_accuracy_pct AS quiz_min_accuracy, c.name AS child_name
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            JOIN children c ON c.id = a.child_id
            WHERE a.id = ?
            """,
            (attempt_id,),
        ).fetchone()

    out = serialize_quiz_attempt(updated)
    out["auto_next_math_scheduled"] = False
    out["auto_next_difficulty_label"] = ""
    return out


# -------------------- Study: Escrita à Mão no Caderno --------------------

@app.post("/api/parent/study/writing/suggest")
def api_suggest_writing_task(payload: SuggestWritingRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
    suggestion, used = suggest_writing_task_with_ai(ai_settings, payload.theme_hint, payload.min_lines, payload.mode)
    return {"suggestion": suggestion, "provider_used": used}


@app.post("/api/parent/study/writing")
def api_create_writing_task(payload: CreateWritingTaskRequest, _=Depends(require_parent)):
    target_ids = list(dict.fromkeys(payload.child_ids or ([payload.child_id] if payload.child_id is not None else [])))
    if not target_ids:
        raise HTTPException(status_code=400, detail="Selecione ao menos um filho")
    now = utc_now_iso()
    created_list = []
    with get_conn() as conn:
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        for cid in target_ids:
            if cid not in names:
                raise HTTPException(status_code=404, detail=f"Filho {cid} não encontrado")
            cur = conn.execute(
                """
                INSERT INTO writing_tasks (child_id, mode, theme, reference_text, min_lines, reward_minutes, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (cid, payload.mode, payload.theme.strip(), payload.reference_text.strip(), payload.min_lines, payload.reward_minutes, now, now),
            )
            row = conn.execute("SELECT * FROM writing_tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
            created_list.append(serialize_writing_task(row, names))
    return created_list[0] if len(created_list) == 1 else {"writing_tasks": created_list}


@app.put("/api/parent/study/writing/{writing_id}")
def api_update_writing_task(writing_id: int, payload: UpdateWritingTaskRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        existing = conn.execute("SELECT * FROM writing_tasks WHERE id = ?", (writing_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Atividade de escrita não encontrada")
        data = payload.model_dump(exclude_none=True)
        if "child_id" in data:
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (data["child_id"],)).fetchone():
                raise HTTPException(status_code=404, detail="Filho não encontrado")
        fields, values = [], []
        for k, v in data.items():
            if k == "is_active":
                v = 1 if v else 0
            elif isinstance(v, str):
                v = v.strip()
            fields.append(f"{k} = ?")
            values.append(v)
        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(writing_id)
        conn.execute(f"UPDATE writing_tasks SET {', '.join(fields)} WHERE id = ?", values)
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM writing_tasks WHERE id = ?", (writing_id,)).fetchone()
    return serialize_writing_task(updated, names)


@app.delete("/api/parent/study/writing/{writing_id}")
def api_delete_writing_task(writing_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        res = conn.execute("DELETE FROM writing_tasks WHERE id = ?", (writing_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Atividade de escrita não encontrada")
    return {"ok": True}


@app.get("/api/child/study/writing")
def child_list_writing_tasks(child: dict = Depends(require_child)):
    with get_conn() as conn:
        tasks = conn.execute(
            "SELECT * FROM writing_tasks WHERE child_id = ? AND is_active = 1 ORDER BY id DESC",
            (child["id"],),
        ).fetchall()
        subs = conn.execute(
            """
            SELECT ws.*, wt.theme AS writing_theme, wt.min_lines AS writing_min_lines
            FROM writing_submissions ws
            JOIN writing_tasks wt ON wt.id = ws.writing_task_id
            WHERE ws.child_id = ?
            ORDER BY ws.submitted_at DESC LIMIT 25
            """,
            (child["id"],),
        ).fetchall()
    return {
        "writing_tasks": [serialize_writing_task(t) for t in tasks],
        "submissions": [serialize_writing_submission(s) for s in subs],
    }


@app.post("/api/child/study/writing/{writing_id}/submit")
async def child_submit_writing_photo(
    writing_id: int,
    note: str = Form(default=""),
    photo: UploadFile = File(...),
    child: dict = Depends(require_child),
):
    with get_conn() as conn:
        wt = conn.execute(
            "SELECT * FROM writing_tasks WHERE id = ? AND child_id = ? AND is_active = 1",
            (writing_id, child["id"]),
        ).fetchone()
        if not wt:
            raise HTTPException(status_code=404, detail="Atividade de escrita não encontrada")

    photo_file, _ = await save_uploaded_media(photo, f"writing_c{child['id']}_w{writing_id}", "photo")
    now = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO writing_submissions (writing_task_id, child_id, status, photo_filename, child_note, requested_minutes, submitted_at)
            VALUES (?, ?, 'pending', ?, ?, ?, ?)
            """,
            (writing_id, child["id"], photo_file, note.strip(), wt["reward_minutes"], now),
        )
        # Ideia #5: apos o filho enviar a foto da escrita, ela some da lista aberta (fica na fila de aprovacao e no Relatorio!)
        conn.execute("UPDATE writing_tasks SET is_active = 0, updated_at = ? WHERE id = ?", (now, writing_id))
        log_event(conn, child["id"], "writing_submitted", 0, f"Enviou foto da escrita no caderno: {wt['theme']}")
        created = conn.execute(
            """
            SELECT ws.*, wt.theme AS writing_theme, wt.min_lines AS writing_min_lines, c.name AS child_name
            FROM writing_submissions ws
            JOIN writing_tasks wt ON wt.id = ws.writing_task_id
            JOIN children c ON c.id = ws.child_id
            WHERE ws.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return serialize_writing_submission(created)


@app.post("/api/parent/study/writing-submissions/{submission_id}/review")
async def parent_review_writing_submission(
    submission_id: int,
    action: str = Form(...),  # approve | reject
    awarded_minutes: Optional[int] = Form(default=None),
    feedback: str = Form(default=""),
    audio: Optional[UploadFile] = File(default=None),
    _=Depends(require_parent),
):
    if action not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="Ação inválida")
    audio_file = None
    if audio is not None:
        audio_file, _ = await save_uploaded_media(audio, f"parent_write_{submission_id}", "audio")
    now = utc_now_iso()
    with get_conn() as conn:
        sub = conn.execute(
            "SELECT ws.*, wt.theme AS writing_theme FROM writing_submissions ws JOIN writing_tasks wt ON wt.id = ws.writing_task_id WHERE ws.id = ?",
            (submission_id,),
        ).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Entrega de escrita não encontrada")
        if sub["status"] != "pending":
            raise HTTPException(status_code=400, detail="Esta escrita já foi avaliada")

        if action == "approve":
            mins = awarded_minutes if awarded_minutes is not None else sub["requested_minutes"]
            conn.execute(
                """
                UPDATE writing_submissions
                SET status = 'approved', awarded_minutes = ?, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename),
                    photo_filename = NULL, reviewed_at = ?
                WHERE id = ?
                """,
                (mins, feedback.strip(), audio_file, now, submission_id),
            )
            conn.execute("UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?", (mins * 60, sub["child_id"]))
            log_event(conn, sub["child_id"], "writing_approved", mins * 60, f"Escrita aprovada: {sub['writing_theme']} (+{mins} min)")
        else:
            conn.execute(
                """
                UPDATE writing_submissions
                SET status = 'rejected', awarded_minutes = 0, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename),
                    photo_filename = NULL, reviewed_at = ?
                WHERE id = ?
                """,
                (feedback.strip() or "Capriche mais na letra e tente novamente.", audio_file, now, submission_id),
            )
            conn.execute("UPDATE writing_tasks SET is_active = 1, updated_at = ? WHERE id = ?", (now, sub["writing_task_id"]))
            log_event(conn, sub["child_id"], "writing_rejected", 0, f"Escrita devolvida: {sub['writing_theme']}")

        # Apaga foto da folha do caderno automaticamente após avaliação
        delete_upload_safe(sub["photo_filename"])
        updated = conn.execute(
            """
            SELECT ws.*, wt.theme AS writing_theme, wt.min_lines AS writing_min_lines, c.name AS child_name
            FROM writing_submissions ws
            JOIN writing_tasks wt ON wt.id = ws.writing_task_id
            JOIN children c ON c.id = ws.child_id
            WHERE ws.id = ?
            """,
            (submission_id,),
        ).fetchone()
    return serialize_writing_submission(updated)


# -------------------- Study: Leitura de Livro Físico e Filmes --------------------

def _create_book_record(
    conn,
    child_id: int,
    title: str,
    total_pages: int,
    mins_session: int,
    bonus_mins: int,
    gen_ai: bool,
    instructions: str = "",
    cover_filename: str | None = None,
    media_type: str = "book",
    qa_bonus_minutes: int = 60,
):
    mtype = "movie" if media_type == "movie" else "book"
    clean_title = (title or "").strip()
    if mtype == "movie":
        is_setup_pending = not clean_title
        eff_pages = 1
        default_title = "Filme a escolher"
    else:
        is_setup_pending = (not clean_title) or total_pages <= 0
        eff_pages = max(0, total_pages)
        default_title = "Livro a escolher"

    status = "awaiting_setup" if is_setup_pending else "reading"
    questions = []
    if gen_ai and not is_setup_pending:
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
        questions, _ = generate_book_questions_with_ai(ai_settings, clean_title, media_type=mtype)
    now = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO books (
            child_id, media_type, title, total_pages, current_page,
            minutes_per_session, completion_bonus_minutes, qa_bonus_minutes,
            verification_questions_json, status, cover_photo_filename, instructions,
            created_at, updated_at
        )
        VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            child_id,
            mtype,
            clean_title or default_title,
            eff_pages,
            mins_session,
            bonus_mins,
            max(0, int(qa_bonus_minutes)),
            json.dumps(questions, ensure_ascii=False),
            status,
            cover_filename,
            (instructions or "").strip(),
            now,
            now,
        ),
    )
    names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
    row = conn.execute("SELECT * FROM books WHERE id = ?", (cur.lastrowid,)).fetchone()
    return serialize_book(row, names)


@app.post("/api/parent/study/books")
def api_parent_create_book(payload: CreateBookRequest, _=Depends(require_parent)):
    target_ids = list(dict.fromkeys(payload.child_ids or ([payload.child_id] if payload.child_id is not None else [])))
    if not target_ids:
        raise HTTPException(status_code=400, detail="Selecione ao menos um filho")
    created = []
    with get_conn() as conn:
        for cid in target_ids:
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (cid,)).fetchone():
                raise HTTPException(status_code=404, detail=f"Filho {cid} não encontrado")
            created.append(
                _create_book_record(
                    conn,
                    cid,
                    payload.title,
                    payload.total_pages,
                    payload.minutes_per_session,
                    payload.completion_bonus_minutes,
                    payload.generate_ai_questions,
                    instructions=payload.instructions,
                    media_type=payload.media_type,
                    qa_bonus_minutes=payload.qa_bonus_minutes,
                )
            )
    return created[0] if len(created) == 1 else {"books": created}


@app.put("/api/parent/study/books/{book_id}")
def api_parent_update_book(book_id: int, payload: UpdateBookRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        existing = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Livro/Filme não encontrado")
        data = payload.model_dump(exclude_none=True)
        regen = bool(data.pop("regenerate_ai_questions", False))
        if "child_id" in data:
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (data["child_id"],)).fetchone():
                raise HTTPException(status_code=404, detail="Filho não encontrado")

        new_mtype = data.get("media_type") or existing["media_type"] or "book"
        new_title = (data.get("title") if "title" in data else existing["title"] or "").strip()
        new_pages = data.get("total_pages") if "total_pages" in data else existing["total_pages"]
        if new_mtype == "movie":
            new_pages = 1
            data["total_pages"] = 1
            if not new_title:
                new_title = "Filme a escolher"
        else:
            if not new_title:
                new_title = "Livro a escolher"
        if "title" in data:
            data["title"] = new_title

        # Atualiza status se estava awaiting_setup e agora tem título (+ páginas se livro)
        is_placeholder = new_title in ("Livro a escolher", "Filme a escolher", "")
        if existing["status"] == "awaiting_setup":
            if new_mtype == "movie" and not is_placeholder:
                data["status"] = "reading"
            elif new_mtype == "book" and not is_placeholder and int(new_pages or 0) > 0:
                data["status"] = "reading"

        title_changed = ("title" in data and new_title != existing["title"] and not is_placeholder)
        if (regen or title_changed) and not is_placeholder:
            ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
            qs, _ = generate_book_questions_with_ai(ai_settings, new_title, media_type=new_mtype)
            data["verification_questions_json"] = json.dumps(qs, ensure_ascii=False)

        fields, values = [], []
        for k, v in data.items():
            if isinstance(v, str) and k != "verification_questions_json":
                v = v.strip()
            fields.append(f"{k} = ?")
            values.append(v)
        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(book_id)
        conn.execute(f"UPDATE books SET {', '.join(fields)} WHERE id = ?", values)
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
    return serialize_book(updated, names)


@app.post("/api/child/study/books/{book_id}/setup")
async def api_child_setup_book(
    book_id: int,
    title: str = Form(...),
    total_pages: int = Form(default=1),
    cover_photo: Optional[UploadFile] = File(default=None),
    child: dict = Depends(require_child),
):
    """Ideia #2: o próprio filho escolhe o livro ou filme, informa título (e páginas/foto da capa se livro)!"""
    clean_title = title.strip()
    with get_conn() as conn:
        book = conn.execute("SELECT * FROM books WHERE id = ? AND child_id = ?", (book_id, child["id"])).fetchone()
        if not book:
            raise HTTPException(status_code=404, detail="Atividade de leitura/filme não encontrada")
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())

    mtype = book["media_type"] or "book"
    is_movie = mtype == "movie"
    if len(clean_title) < 2:
        raise HTTPException(status_code=400, detail="Digite o título do filme" if is_movie else "Digite o título do livro")
    if is_movie:
        eff_pages = 1
    else:
        if total_pages < 5 or total_pages > 2000:
            raise HTTPException(status_code=400, detail="Informe o número total de páginas (entre 5 e 2000)")
        eff_pages = total_pages

    cover_file = None
    if cover_photo is not None:
        cover_file, _ = await save_uploaded_media(cover_photo, f"book_cover_c{child['id']}_b{book_id}", "photo")

    questions, _ = generate_book_questions_with_ai(ai_settings, clean_title, media_type=mtype)
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE books
            SET title = ?, total_pages = ?, status = 'reading',
                verification_questions_json = ?,
                cover_photo_filename = COALESCE(?, cover_photo_filename),
                updated_at = ?
            WHERE id = ?
            """,
            (clean_title, eff_pages, json.dumps(questions, ensure_ascii=False), cover_file, now, book_id),
        )
        desc = f"Escolheu o filme '{clean_title}'" if is_movie else f"Escolheu o livro '{clean_title}' ({eff_pages} págs)"
        log_event(conn, child["id"], "book_setup_completed", 0, desc)
        names = {child["id"]: child["name"]}
        updated = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
    return serialize_book(updated, names)


@app.post("/api/child/study/books")
def api_child_create_book(payload: CreateBookRequest, child: dict = Depends(require_child)):
    with get_conn() as conn:
        return _create_book_record(
            conn, child["id"], payload.title, payload.total_pages,
            payload.minutes_per_session, payload.completion_bonus_minutes, payload.generate_ai_questions,
            instructions=payload.instructions, media_type=payload.media_type,
        )


@app.delete("/api/parent/study/books/{book_id}")
def api_parent_delete_book(book_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        res = conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Livro/Filme não encontrado")
    return {"ok": True}


@app.get("/api/child/study/books")
def api_child_list_books(child: dict = Depends(require_child)):
    with get_conn() as conn:
        names = {child["id"]: child["name"]}
        books = conn.execute("SELECT * FROM books WHERE child_id = ? ORDER BY id DESC", (child["id"],)).fetchall()
        logs = conn.execute(
            """
            SELECT bl.*, b.title AS book_title, b.total_pages AS book_total_pages, b.media_type AS book_media_type
            FROM book_logs bl
            JOIN books b ON b.id = bl.book_id
            WHERE bl.child_id = ?
            ORDER BY bl.submitted_at DESC LIMIT 30
            """,
            (child["id"],),
        ).fetchall()
    return {
        "books": [serialize_book(b, names) for b in books],
        "logs": [serialize_book_log(l) for l in logs],
    }


@app.post("/api/child/study/books/{book_id}/log")
async def api_child_log_book_reading(
    book_id: int,
    entry_type: str = Form(default="progress"),  # progress | final_summary
    to_page: int = Form(default=1),
    summary_text: str = Form(default=""),
    qa_answers_json: str = Form(default="[]"),
    qa_bonus_requested: bool = Form(default=False),
    audio: Optional[UploadFile] = File(default=None),
    qa_audio_1: Optional[UploadFile] = File(default=None),
    qa_audio_2: Optional[UploadFile] = File(default=None),
    qa_audio_3: Optional[UploadFile] = File(default=None),
    child: dict = Depends(require_child),
):
    if entry_type not in ("progress", "final_summary"):
        raise HTTPException(status_code=400, detail="Tipo inválido (use progress ou final_summary)")
    with get_conn() as conn:
        book = conn.execute("SELECT * FROM books WHERE id = ? AND child_id = ?", (book_id, child["id"])).fetchone()
        if not book:
            raise HTTPException(status_code=404, detail="Livro/Filme não encontrado")

    is_movie = (book["media_type"] or "book") == "movie"
    if is_movie:
        entry_type = "final_summary"

    qa_uploads = [qa_audio_1, qa_audio_2, qa_audio_3]
    has_qa_audio = any(u is not None for u in qa_uploads)

    if entry_type == "final_summary" and not summary_text.strip() and audio is None and not has_qa_audio:
        msg = "Explique o que assistiu no filme escrevendo ou gravando um áudio curto!" if is_movie else "Explique o que leu escrevendo ou gravando um áudio curto!"
        raise HTTPException(status_code=400, detail=msg)

    audio_file = None
    if audio is not None:
        audio_file, _ = await save_uploaded_media(audio, f"book_c{child['id']}_b{book_id}", "audio")

    qa_audio_files: list[str | None] = []
    if has_qa_audio:
        for idx, up in enumerate(qa_uploads, start=1):
            if up is not None:
                fn, _ = await save_uploaded_media(up, f"book_qa{idx}_c{child['id']}_b{book_id}", "audio")
                qa_audio_files.append(fn)
            else:
                qa_audio_files.append(None)

    qa_bonus_int = 1 if (entry_type == "final_summary" and (qa_bonus_requested or has_qa_audio)) else 0
    extra_qa_mins = int(book["qa_bonus_minutes"] or 0) if qa_bonus_int else 0

    if is_movie:
        clamped_to = 1
        req_mins = book["completion_bonus_minutes"] + extra_qa_mins
    else:
        clamped_to = max(book["current_page"], min(book["total_pages"], to_page))
        base_mins = book["completion_bonus_minutes"] if entry_type == "final_summary" else book["minutes_per_session"]
        req_mins = base_mins + extra_qa_mins
    now = utc_now_iso()

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO book_logs (
                book_id, child_id, entry_type, from_page, to_page,
                summary_text, audio_filename, qa_answers_json,
                qa_bonus_requested, qa_audio_filenames_json,
                status, requested_minutes, submitted_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                book_id, child["id"], entry_type, book["current_page"], clamped_to,
                summary_text.strip(), audio_file, qa_answers_json,
                qa_bonus_int, json.dumps(qa_audio_files, ensure_ascii=False),
                req_mins, now,
            ),
        )
        bonus_tag = f" (+3 perguntas em áudio: +{extra_qa_mins} min!)" if qa_bonus_int else ""
        if is_movie:
            desc = f"Assistiu ao filme '{book['title']}' e enviou resumo!{bonus_tag}"
        elif entry_type == "final_summary":
            desc = f"Finalizou livro '{book['title']}' e enviou explicação!{bonus_tag}"
        else:
            desc = f"Leu '{book['title']}' até a pág. {clamped_to}/{book['total_pages']}"
        log_event(conn, child["id"], "book_reading_submitted", 0, desc)
        created = conn.execute(
            """
            SELECT bl.*, b.title AS book_title, b.total_pages AS book_total_pages,
                   b.media_type AS book_media_type, b.qa_bonus_minutes AS book_qa_bonus_minutes,
                   b.verification_questions_json AS book_questions_json, c.name AS child_name
            FROM book_logs bl
            JOIN books b ON b.id = bl.book_id
            JOIN children c ON c.id = bl.child_id
            WHERE bl.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return serialize_book_log(created)


@app.post("/api/parent/study/book-logs/{log_id}/review")
async def api_parent_review_book_log(
    log_id: int,
    action: str = Form(...),  # approve | reject
    awarded_minutes: Optional[int] = Form(default=None),
    feedback: str = Form(default=""),
    audio: Optional[UploadFile] = File(default=None),
    _=Depends(require_parent),
):
    if action not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="Ação inválida")
    parent_audio = None
    if audio is not None:
        parent_audio, _ = await save_uploaded_media(audio, f"parent_book_{log_id}", "audio")
    now = utc_now_iso()

    with get_conn() as conn:
        bl = conn.execute(
            "SELECT bl.*, b.title AS book_title, b.total_pages AS book_total_pages, b.media_type AS book_media_type FROM book_logs bl JOIN books b ON b.id = bl.book_id WHERE bl.id = ?",
            (log_id,),
        ).fetchone()
        if not bl:
            raise HTTPException(status_code=404, detail="Registro de leitura/filme não encontrado")
        if bl["status"] != "pending":
            raise HTTPException(status_code=400, detail="Este registro já foi avaliado")

        qa_files_to_delete = json.loads(bl["qa_audio_filenames_json"] or "[]") if "qa_audio_filenames_json" in bl.keys() else []
        is_movie = (bl["book_media_type"] or "book") == "movie"
        if action == "approve":
            mins = awarded_minutes if awarded_minutes is not None else bl["requested_minutes"]
            conn.execute(
                """
                UPDATE book_logs
                SET status = 'approved', awarded_minutes = ?, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename),
                    audio_filename = NULL, qa_audio_filenames_json = '[]', reviewed_at = ?
                WHERE id = ?
                """,
                (mins, feedback.strip(), parent_audio, now, log_id),
            )
            new_status = "completed" if (is_movie or bl["entry_type"] == "final_summary" or bl["to_page"] >= bl["book_total_pages"]) else "reading"
            conn.execute(
                "UPDATE books SET current_page = MAX(current_page, ?), status = ?, updated_at = ? WHERE id = ?",
                (bl["to_page"], new_status, now, bl["book_id"]),
            )
            conn.execute("UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?", (mins * 60, bl["child_id"]))
            if is_movie:
                label = "Filme concluído"
            else:
                label = "Bônus livro concluído" if bl["entry_type"] == "final_summary" else f"Leitura até pág. {bl['to_page']}"
            log_event(conn, bl["child_id"], "book_reading_approved", mins * 60, f"{label} ({bl['book_title']}) +{mins} min")
        else:
            default_rej = "Conte um pouco mais detalhes sobre o que você assistiu no filme!" if is_movie else "Conte um pouco mais detalhes sobre o que você leu!"
            conn.execute(
                """
                UPDATE book_logs
                SET status = 'rejected', awarded_minutes = 0, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename),
                    audio_filename = NULL, qa_audio_filenames_json = '[]', reviewed_at = ?
                WHERE id = ?
                """,
                (feedback.strip() or default_rej, parent_audio, now, log_id),
            )
            kind_lbl = "Filme recusado" if is_movie else "Leitura recusada"
            log_event(conn, bl["child_id"], "book_reading_rejected", 0, f"{kind_lbl}: {bl['book_title']}")

        # Apaga automaticamente todos os áudios gravados pelo filho após avaliação (economia de memória)
        delete_upload_safe(bl["audio_filename"])
        for qfn in qa_files_to_delete:
            delete_upload_safe(qfn)
        updated = conn.execute(
            """
            SELECT bl.*, b.title AS book_title, b.total_pages AS book_total_pages,
                   b.media_type AS book_media_type, b.qa_bonus_minutes AS book_qa_bonus_minutes,
                   b.verification_questions_json AS book_questions_json, c.name AS child_name
            FROM book_logs bl
            JOIN books b ON b.id = bl.book_id
            JOIN children c ON c.id = bl.child_id
            WHERE bl.id = ?
            """,
            (log_id,),
        ).fetchone()
    return serialize_book_log(updated)


# -------------------- Parent & Child: Training (Foco Futebol) --------------------

@app.post("/api/parent/training/fetch-link")
def parent_fetch_training_link(payload: FetchTrainingLinkRequest, _=Depends(require_parent)):
    try:
        info = download_video_from_link(payload.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Não foi possível baixar o vídeo deste link: {exc}")
    if info.get("video_mode") == "youtube_embed" and info.get("youtube_id"):
        info["preview_url"] = f"/api/training/yt-player/{info['youtube_id']}?start=0&end=0&loop=0&locked=0"
    else:
        info["preview_url"] = f"/api/training/temp/{info['temp_filename']}"
    return info


@app.post("/api/parent/training/upload-temp")
async def parent_upload_training_temp(
    video: UploadFile = File(...),
    title: str = Form(default="Treino de Futebol"),
    _=Depends(require_parent),
):
    """Permite ao pai enviar um vídeo direto da galeria do celular para cortar no cortador visual."""
    raw = await video.read()
    if len(raw) < 1024:
        raise HTTPException(status_code=400, detail="Arquivo de vídeo inválido ou vazio")
    if len(raw) > 85 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Vídeo muito grande (máx 85 MB)")
    ext = Path(video.filename or "").suffix.lower()
    if ext not in (".mp4", ".mov", ".webm", ".3gp", ".mkv"):
        ext = ".mp4"
    temp_id = f"up_{secrets.token_hex(8)}"
    dest = TRAINING_TEMP_DIR / f"{temp_id}{ext}"
    dest.write_bytes(raw)

    # Remux rápido para faststart se não for MP4 válido
    if ext != ".mp4" or not is_android_playable_mp4(dest):
        import subprocess
        ffmpeg = get_ffmpeg_exe()
        remux = TRAINING_TEMP_DIR / f"{temp_id}_fast.mp4"
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(dest), "-c", "copy", "-movflags", "+faststart", str(remux)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45,
        )
        if proc.returncode == 0 and is_android_playable_mp4(remux):
            dest.unlink(missing_ok=True)
            dest = remux
        else:
            remux.unlink(missing_ok=True)

    dur = probe_video_duration(dest)
    return {
        "temp_filename": dest.name,
        "youtube_id": "",
        "video_mode": "mp4",
        "preview_url": f"/api/training/temp/{dest.name}",
        "title": (title or "Treino de Futebol").strip()[:120],
        "duration_seconds": round(dur, 2),
        "source_url": "galeria_celular",
    }


@app.post("/api/parent/training/library/save-trimmed")
def parent_save_trimmed_library(payload: SaveTrimmedLibraryRequest, _=Depends(require_parent)):
    if payload.end_sec is not None and payload.end_sec > 0 and payload.end_sec <= payload.start_sec:
        raise HTTPException(status_code=400, detail="O tempo final do corte deve ser maior que o inicial.")

    if payload.temp_filename.startswith("yt:"):
        import re
        yt_id = payload.temp_filename[3:].strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", yt_id):
            raise HTTPException(status_code=400, detail="ID de vídeo do YouTube inválido.")
        lib_filename = f"yt:{yt_id}"
        final_duration = round(max(1.0, (payload.end_sec - payload.start_sec) if (payload.end_sec and payload.end_sec > payload.start_sec) else 60.0), 2)
    else:
        safe_temp = Path(payload.temp_filename).name
        source_path = TRAINING_TEMP_DIR / safe_temp
        if not source_path.exists():
            raise HTTPException(status_code=404, detail="Vídeo temporário não encontrado. Envie ou cole o link novamente.")
        try:
            lib_filename, final_duration = trim_video_to_library(
                source_path=source_path,
                start_sec=payload.start_sec,
                end_sec=payload.end_sec,
                delete_source=True,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Erro ao cortar o vídeo: {exc}")

    now = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_library (
                title, description, source_url, video_filename,
                duration_seconds, trim_start_sec, trim_end_sec,
                default_goal, default_reward_minutes, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.title.strip(),
                payload.description.strip(),
                payload.source_url.strip(),
                lib_filename,
                final_duration,
                payload.start_sec,
                payload.end_sec,
                payload.default_goal.strip(),
                payload.default_reward_minutes,
                now,
                now,
            ),
        )
        created = conn.execute("SELECT * FROM training_library WHERE id = ?", (cur.lastrowid,)).fetchone()
    return serialize_library_item(created)


@app.get("/api/parent/training/library")
def parent_list_training_library(_=Depends(require_parent)):
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM training_library ORDER BY id DESC").fetchall()
    return {"items": [serialize_library_item(r) for r in rows]}


@app.delete("/api/parent/training/library/{library_id}")
def parent_delete_training_library(library_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        item = conn.execute("SELECT * FROM training_library WHERE id = ?", (library_id,)).fetchone()
        if not item:
            raise HTTPException(status_code=404, detail="Treino não encontrado na biblioteca")
        conn.execute("DELETE FROM training_library WHERE id = ?", (library_id,))
        delete_library_video_safe(item["video_filename"])
    return {"ok": True}


@app.post("/api/parent/training/suggest")
def parent_suggest_football_trainings(payload: SuggestTrainingsRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        ai_settings = dict(conn.execute("SELECT * FROM ai_settings WHERE id = 1").fetchone())
    suggestions, used = suggest_football_trainings_with_ai(ai_settings, payload.focus_hint, payload.count)
    return {"suggestions": suggestions, "provider_used": used}


@app.post("/api/parent/trainings")
def parent_assign_training(payload: CreateTrainingRequest, _=Depends(require_parent)):
    now = utc_now_iso()
    mode = payload.assignment_mode
    child_id = payload.child_id if mode == "single" else None

    with get_conn() as conn:
        lib = conn.execute("SELECT * FROM training_library WHERE id = ?", (payload.library_id,)).fetchone()
        if not lib:
            raise HTTPException(status_code=404, detail="Vídeo de treino não encontrado na biblioteca")
        if mode == "single":
            if child_id is None:
                raise HTTPException(status_code=400, detail="Selecione o filho para treino individual")
            if not conn.execute("SELECT 1 FROM children WHERE id = ?", (child_id,)).fetchone():
                raise HTTPException(status_code=404, detail="Filho não encontrado")

        title = (payload.title or "").strip() or lib["title"]
        goal = (payload.goal_text if payload.goal_text is not None else lib["default_goal"]).strip()
        mins = payload.reward_minutes if payload.reward_minutes is not None else lib["default_reward_minutes"]

        cur = conn.execute(
            """
            INSERT INTO trainings (
                library_id, child_id, assignment_mode, title, goal_text,
                reward_minutes, allow_slowmo_loop, is_active, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                payload.library_id,
                child_id,
                mode,
                title,
                goal,
                mins,
                1 if payload.allow_slowmo_loop else 0,
                now,
                now,
            ),
        )
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        created = conn.execute(
            """
            SELECT tr.*, l.video_filename AS lib_video_filename, l.duration_seconds AS lib_duration_seconds,
                   l.trim_start_sec AS lib_trim_start_sec, l.trim_end_sec AS lib_trim_end_sec
            FROM trainings tr
            JOIN training_library l ON l.id = tr.library_id
            WHERE tr.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return serialize_training(created, names)


@app.put("/api/parent/trainings/{training_id}")
def parent_update_training(training_id: int, payload: UpdateTrainingRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        existing = conn.execute("SELECT * FROM trainings WHERE id = ?", (training_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Treino não encontrado")
        data = payload.model_dump(exclude_none=True)
        fields, values = [], []
        for k, v in data.items():
            if k in ("allow_slowmo_loop", "is_active"):
                v = 1 if v else 0
            elif isinstance(v, str):
                v = v.strip()
            fields.append(f"{k} = ?")
            values.append(v)
        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(training_id)
        conn.execute(f"UPDATE trainings SET {', '.join(fields)} WHERE id = ?", values)
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        updated = conn.execute(
            """
            SELECT tr.*, l.video_filename AS lib_video_filename, l.duration_seconds AS lib_duration_seconds,
                   l.trim_start_sec AS lib_trim_start_sec, l.trim_end_sec AS lib_trim_end_sec
            FROM trainings tr
            JOIN training_library l ON l.id = tr.library_id
            WHERE tr.id = ?
            """,
            (training_id,),
        ).fetchone()
    return serialize_training(updated, names)


@app.delete("/api/parent/trainings/{training_id}")
def parent_delete_training(training_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        res = conn.execute("DELETE FROM trainings WHERE id = ?", (training_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Treino não encontrado")
    return {"ok": True}


@app.get("/api/child/trainings")
def child_list_trainings(child: dict = Depends(require_child)):
    with get_conn() as conn:
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM children").fetchall()}
        rows = conn.execute(
            """
            SELECT tr.*, l.video_filename AS lib_video_filename, l.duration_seconds AS lib_duration_seconds,
                   l.trim_start_sec AS lib_trim_start_sec, l.trim_end_sec AS lib_trim_end_sec
            FROM trainings tr
            JOIN training_library l ON l.id = tr.library_id
            WHERE tr.is_active = 1
              AND (tr.assignment_mode = 'duo' OR tr.child_id = ?)
            ORDER BY tr.id DESC
            """,
            (child["id"],),
        ).fetchall()
        subs = conn.execute(
            """
            SELECT ts.*, tr.title AS training_title, tr.goal_text AS training_goal
            FROM training_submissions ts
            JOIN trainings tr ON tr.id = ts.training_id
            WHERE ts.child_id = ? OR ts.is_duo = 1
            ORDER BY ts.submitted_at DESC
            LIMIT 25
            """,
            (child["id"],),
        ).fetchall()
    return {
        "trainings": [serialize_training(r, names) for r in rows],
        "submissions": [serialize_training_submission(s) for s in subs],
    }


@app.post("/api/child/trainings/{training_id}/submit")
async def child_submit_training_video(
    training_id: int,
    note: str = Form(default=""),
    video: UploadFile = File(...),
    child: dict = Depends(require_child),
):
    with get_conn() as conn:
        tr = conn.execute(
            """
            SELECT * FROM trainings
            WHERE id = ? AND is_active = 1
              AND (assignment_mode = 'duo' OR child_id = ?)
            """,
            (training_id, child["id"]),
        ).fetchone()
        if not tr:
            raise HTTPException(status_code=404, detail="Treino não encontrado")

    raw = await video.read()
    # Permite vídeo completo mais longo do treinamento (até 150 MB em qualidade otimizada)
    if len(raw) > 150 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Vídeo muito grande (máx 150 MB). Grave em qualidade média/leve.")
    ext = Path(video.filename or "treino.mp4").suffix.lower()
    if ext not in (".mp4", ".mov", ".webm", ".3gp", ".mkv"):
        ext = ".mp4"
    filename = f"train_c{child['id']}_tr{training_id}_{secrets.token_hex(8)}{ext}"
    saved_path = UPLOAD_DIR / filename
    saved_path.write_bytes(raw)
    cleanup_old_uploads(3)

    dur = 0.0
    try:
        dur = probe_video_duration(saved_path)
    except Exception:
        dur = 0.0

    now = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_submissions (
                training_id, child_id, status, child_note,
                video_filename, duration_seconds, requested_minutes,
                is_duo, submitted_at
            )
            VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?)
            """,
            (
                training_id,
                child["id"],
                note.strip(),
                filename,
                dur,
                tr["reward_minutes"],
                1 if tr["assignment_mode"] == "duo" else 0,
                now,
            ),
        )
        log_event(conn, child["id"], "training_submitted", 0, f"Enviou vídeo do treino: {tr['title']}")
        created = conn.execute(
            """
            SELECT ts.*, tr.title AS training_title, tr.goal_text AS training_goal, c.name AS child_name
            FROM training_submissions ts
            JOIN trainings tr ON tr.id = ts.training_id
            JOIN children c ON c.id = ts.child_id
            WHERE ts.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return serialize_training_submission(created)


@app.post("/api/parent/training-submissions/{submission_id}/review")
async def parent_review_training_submission(
    submission_id: int,
    action: str = Form(...),  # approve | reject
    awarded_minutes: Optional[int] = Form(default=None),
    feedback: str = Form(default=""),
    audio: Optional[UploadFile] = File(default=None),
    _=Depends(require_parent),
):
    if action not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="Ação inválida (use approve ou reject)")
    audio_file = None
    if audio is not None:
        audio_file, _ = await save_uploaded_media(audio, f"parent_train_{submission_id}", "audio")

    now = utc_now_iso()
    with get_conn() as conn:
        sub = conn.execute(
            """
            SELECT ts.*, tr.title AS training_title, tr.assignment_mode AS training_mode
            FROM training_submissions ts
            JOIN trainings tr ON tr.id = ts.training_id
            WHERE ts.id = ?
            """,
            (submission_id,),
        ).fetchone()
        if not sub:
            raise HTTPException(status_code=404, detail="Vídeo de treino não encontrado")
        if sub["status"] != "pending":
            raise HTTPException(status_code=400, detail="Este vídeo de treino já foi avaliado")

        if action == "approve":
            mins = awarded_minutes if awarded_minutes is not None else sub["requested_minutes"]
            conn.execute(
                """
                UPDATE training_submissions
                SET status = 'approved', awarded_minutes = ?, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename),
                    video_filename = NULL, reviewed_at = ?
                WHERE id = ?
                """,
                (mins, feedback.strip(), audio_file, now, submission_id),
            )
            if sub["training_mode"] == "duo" or sub["is_duo"]:
                for kid in conn.execute("SELECT id FROM children").fetchall():
                    conn.execute(
                        "UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?",
                        (mins * 60, kid["id"]),
                    )
                    log_event(
                        conn,
                        kid["id"],
                        "training_approved_duo",
                        mins * 60,
                        f"Treino em dupla aprovado: {sub['training_title']} (+{mins} min)",
                    )
            else:
                conn.execute(
                    "UPDATE children SET remaining_seconds = remaining_seconds + ? WHERE id = ?",
                    (mins * 60, sub["child_id"]),
                )
                log_event(
                    conn,
                    sub["child_id"],
                    "training_approved",
                    mins * 60,
                    f"Treino aprovado: {sub['training_title']} (+{mins} min)",
                )
            # Ideia #6: treino realizado e aprovado some da lista ativa (continua na Biblioteca e no Relatorio!)
            conn.execute("UPDATE trainings SET is_active = 0, updated_at = ? WHERE id = ?", (now, sub["training_id"]))
        else:
            conn.execute(
                """
                UPDATE training_submissions
                SET status = 'rejected', awarded_minutes = 0, parent_feedback = ?,
                    parent_audio_filename = COALESCE(?, parent_audio_filename),
                    video_filename = NULL, reviewed_at = ?
                WHERE id = ?
                """,
                (feedback.strip() or "Refaça o treino com mais atenção e envie novamente.", audio_file, now, submission_id),
            )
            log_event(conn, sub["child_id"], "training_rejected", 0, f"Treino recusado: {sub['training_title']}")

        # Economia de memória: apaga imediatamente do disco o vídeo longo gravado pelo filho!
        delete_upload_safe(sub["video_filename"])

        updated = conn.execute(
            """
            SELECT ts.*, tr.title AS training_title, tr.goal_text AS training_goal, c.name AS child_name
            FROM training_submissions ts
            JOIN trainings tr ON tr.id = ts.training_id
            JOIN children c ON c.id = ts.child_id
            WHERE ts.id = ?
            """,
            (submission_id,),
        ).fetchone()
    return serialize_training_submission(updated)


# -------------------- Remote OTA App Updates (Sem pegar celular dos filhos) --------------------

@app.post("/api/parent/app-releases/upload")
async def parent_upload_app_release(
    version_code: int = Form(...),
    version_name: str = Form(...),
    app_target: str = Form(default="child"),  # child | parent
    release_notes: str = Form(default=""),
    apk: UploadFile = File(...),
    _=Depends(require_parent),
):
    if app_target not in ("child", "parent"):
        raise HTTPException(status_code=400, detail="app_target deve ser child ou parent")
    raw = await apk.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="APK muito grande (máx 80 MB)")
    sha = hashlib.sha256(raw).hexdigest()
    filename = f"guardiao_{app_target}_v{version_code}_{sha[:8]}.apk"
    (RELEASES_DIR / filename).write_bytes(raw)
    now = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO app_releases (app_target, version_code, version_name, apk_filename, sha256, release_notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (app_target, version_code, version_name.strip(), filename, sha, release_notes.strip(), now),
        )
        row = conn.execute("SELECT * FROM app_releases WHERE id = ?", (cur.lastrowid,)).fetchone()
    d = dict(row)
    d["download_url"] = f"/api/releases/{d['apk_filename']}"
    return d


@app.get("/api/child/app-update")
def child_check_app_update(_=Depends(require_child)):
    with get_conn() as conn:
        rel = conn.execute(
            "SELECT * FROM app_releases WHERE app_target = 'child' ORDER BY version_code DESC, id DESC LIMIT 1"
        ).fetchone()
    if not rel:
        return {"has_release": False, "version_code": 1}
    d = dict(rel)
    d["has_release"] = True
    d["download_url"] = f"/api/releases/{d['apk_filename']}"
    return d


@app.get("/api/releases/{filename}")
def download_release_apk(filename: str):
    safe_name = Path(filename).name
    target = RELEASES_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="APK não encontrado")
    return FileResponse(target, media_type="application/vnd.android.package-archive")


@app.get("/api/training/yt-player/{video_id}")
def get_youtube_training_player(
    video_id: str,
    start: int = 0,
    end: int = 0,
    loop: int = 1,
    locked: int = 0,
):
    """Player oficial YouTube IFrame isolado para o cortador do Pai e treino do Filho (0,2s, 0.5x + loop do trecho!)."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise HTTPException(status_code=400, detail="ID de vídeo inválido")
    st = max(0, int(start))
    en = max(0, int(end))
    lp = 1 if loop else 0
    lk = 1 if locked else 0
    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; background: #000; overflow: hidden; font-family: sans-serif; }}
  #wrap {{ position: relative; width: 100%; height: 100%; }}
  #player {{ width: 100%; height: 100%; }}
  .shield-top {{ position: absolute; top: 0; left: 0; right: 0; height: 56px; z-index: 20; background: transparent; }}
  .shield-br {{ position: absolute; bottom: 0; right: 0; width: 120px; height: 48px; z-index: 20; background: transparent; }}
  #err {{ display:none; position:absolute; inset:0; background:#0B1120; color:#FCA5A5; padding:20px; text-align:center; align-items:center; justify-content:center; z-index:30; font-size:14px; }}
</style>
</head>
<body>
<div id="wrap">
  <div id="player"></div>
  {"<div class='shield-top'></div><div class='shield-br'></div>" if lk else ""}
  <div id="err"></div>
</div>
<script src="https://www.youtube.com/iframe_api"></script>
<script>
  var ytPlayer = null;
  var clipStart = {st};
  var clipEnd = {en};
  var clipLoop = {lp} === 1;
  var lastRate = 1.0;

  function onYouTubeIframeAPIReady() {{
    ytPlayer = new YT.Player('player', {{
      width: '100%',
      height: '100%',
      videoId: '{video_id}',
      playerVars: {{
        autoplay: 1,
        controls: 1,
        rel: 0,
        modestbranding: 1,
        playsinline: 1,
        fs: 0,
        iv_load_policy: 3,
        start: clipStart,
        origin: window.location.origin
      }},
      events: {{
        onReady: function(ev) {{
          var dur = 0;
          try {{ dur = Math.floor(ev.target.getDuration() || 0); }} catch(e) {{}}
          if (clipStart > 0) {{ try {{ ev.target.seekTo(clipStart, true); }} catch(e) {{}} }}
          try {{ ev.target.playVideo(); }} catch(e) {{}}
          if (window.AndroidYt && window.AndroidYt.onReady) {{
            window.AndroidYt.onReady(dur);
          }}
        }},
        onStateChange: function(ev) {{
          if (ev.data === YT.PlayerState.ENDED && clipLoop) {{
            try {{ ytPlayer.seekTo(clipStart, true); ytPlayer.playVideo(); }} catch(e) {{}}
          }}
        }},
        onError: function(ev) {{
          var el = document.getElementById('err');
          el.style.display = 'flex';
          el.innerText = 'Este vídeo do YouTube não permite reprodução incorporada (código ' + ev.data + '). Escolha outro vídeo de futebol ou envie da galeria!';
        }}
      }}
    }});
  }}

  setInterval(function() {{
    if (!ytPlayer || !ytPlayer.getCurrentTime) return;
    try {{
      var cur = ytPlayer.getCurrentTime() || 0;
      var dur = Math.floor(ytPlayer.getDuration() || 0);
      var state = ytPlayer.getPlayerState ? ytPlayer.getPlayerState() : -1;
      var playing = (state === 1);
      if (clipLoop && clipEnd > clipStart && playing && cur >= clipEnd) {{
        ytPlayer.seekTo(clipStart, true);
      }}
      if (window.AndroidYt && window.AndroidYt.onTime) {{
        window.AndroidYt.onTime(Math.floor(cur), dur, playing);
      }}
    }} catch(e) {{}}
  }}, 350);

  window.gkSeek = function(sec) {{
    if (ytPlayer && ytPlayer.seekTo) {{ ytPlayer.seekTo(sec, true); }}
  }};
  window.gkPlay = function() {{
    if (ytPlayer && ytPlayer.playVideo) {{ ytPlayer.playVideo(); }}
  }};
  window.gkPause = function() {{
    if (ytPlayer && ytPlayer.pauseVideo) {{ ytPlayer.pauseVideo(); }}
  }};
  window.gkTogglePlay = function() {{
    if (!ytPlayer || !ytPlayer.getPlayerState) return;
    if (ytPlayer.getPlayerState() === 1) ytPlayer.pauseVideo(); else ytPlayer.playVideo();
  }};
  window.gkSetSpeed = function(rate) {{
    lastRate = rate;
    if (ytPlayer && ytPlayer.setPlaybackRate) {{ ytPlayer.setPlaybackRate(rate); }}
  }};
  window.gkSetClip = function(s, e, lp) {{
    clipStart = s;
    clipEnd = e;
    clipLoop = !!lp;
    if (ytPlayer && ytPlayer.seekTo) {{
      ytPlayer.seekTo(s, true);
      ytPlayer.playVideo();
    }}
  }};
</script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/api/training/temp/{filename}")
def get_training_temp_video(filename: str):
    safe_name = Path(filename).name
    target = TRAINING_TEMP_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Vídeo temporário não encontrado")
    return FileResponse(target, media_type="video/mp4")


@app.get("/api/training/library/{filename}")
def get_training_library_video(filename: str):
    safe_name = Path(filename).name
    target = TRAINING_LIBRARY_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Vídeo de treino não encontrado")
    return FileResponse(target, media_type="video/mp4")


@app.get("/api/uploads/{filename}")
def get_upload(filename: str):
    safe_name = Path(filename).name
    target = UPLOAD_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Arquivo não encontrado")
    media_type, _ = mimetypes.guess_type(str(target))
    return FileResponse(target, media_type=media_type or "image/jpeg")


# -------------------- Parent: Improvement Ideas / Backlog --------------------

@app.get("/api/parent/ideas")
def list_ideas(
    target_app: Optional[str] = None,
    status: Optional[str] = None,
    _=Depends(require_parent),
):
    clauses = []
    params = []
    if target_app in ("parent", "child", "both"):
        clauses.append("target_app = ?")
        params.append(target_app)
    if status in ("pending", "done"):
        clauses.append("status = ?")
        params.append(status)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM improvement_ideas
            {where_sql}
            ORDER BY CASE WHEN status = 'pending' THEN 0 ELSE 1 END, id DESC
            """,
            params,
        ).fetchall()
        counts_rows = conn.execute(
            "SELECT target_app, status, COUNT(*) AS cnt FROM improvement_ideas GROUP BY target_app, status"
        ).fetchall()
    counts = {"pending_parent": 0, "pending_child": 0, "pending_both": 0, "done_total": 0}
    for r in counts_rows:
        if r["status"] == "done":
            counts["done_total"] += r["cnt"]
        elif r["target_app"] == "parent":
            counts["pending_parent"] += r["cnt"]
        elif r["target_app"] == "child":
            counts["pending_child"] += r["cnt"]
        else:
            counts["pending_both"] += r["cnt"]
    return {"ideas": [dict(r) for r in rows], "counts": counts}


@app.post("/api/parent/ideas")
def create_idea(payload: CreateIdeaRequest, _=Depends(require_parent)):
    now = utc_now_iso()
    text = payload.content.strip()
    if len(text) < 2:
        raise HTTPException(status_code=400, detail="Escreva a ideia ou melhoria")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO improvement_ideas (target_app, content, status, created_at) VALUES (?, ?, 'pending', ?)",
            (payload.target_app, text, now),
        )
        row = conn.execute("SELECT * FROM improvement_ideas WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


@app.put("/api/parent/ideas/{idea_id}")
def update_idea(idea_id: int, payload: UpdateIdeaRequest, _=Depends(require_parent)):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM improvement_ideas WHERE id = ?", (idea_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Ideia não encontrada")
        new_target = payload.target_app if payload.target_app is not None else row["target_app"]
        new_content = payload.content.strip() if payload.content is not None else row["content"]
        new_status = payload.status if payload.status is not None else row["status"]
        done_at = utc_now_iso() if new_status == "done" and row["status"] != "done" else (None if new_status == "pending" else row["done_at"])
        conn.execute(
            "UPDATE improvement_ideas SET target_app = ?, content = ?, status = ?, done_at = ? WHERE id = ?",
            (new_target, new_content, new_status, done_at, idea_id),
        )
        updated = conn.execute("SELECT * FROM improvement_ideas WHERE id = ?", (idea_id,)).fetchone()
    return dict(updated)


@app.delete("/api/parent/ideas/{idea_id}")
def delete_idea(idea_id: int, _=Depends(require_parent)):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM improvement_ideas WHERE id = ?", (idea_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Ideia não encontrada")
    return {"ok": True}


@app.get("/api/parent/ideas/export")
def export_ideas_markdown(status: str = "pending", _=Depends(require_parent)):
    with get_conn() as conn:
        if status in ("pending", "done"):
            rows = conn.execute(
                "SELECT * FROM improvement_ideas WHERE status = ? ORDER BY id ASC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM improvement_ideas ORDER BY id ASC").fetchall()
    groups = {"parent": [], "child": [], "both": []}
    for r in rows:
        groups.setdefault(r["target_app"], []).append(dict(r))
    lines = ["# Lista de Ideias e Melhorias — Guardião Kids", ""]
    labels = [("parent", "## App do Pai"), ("child", "## App dos Filhos"), ("both", "## Geral / Os Dois")]
    for key, title in labels:
        lines.append(title)
        items = groups.get(key, [])
        if not items:
            lines.append("- *(nenhuma)*")
        else:
            for it in items:
                mark = "x" if it["status"] == "done" else " "
                lines.append(f"- [{mark}] (#{it['id']} • {it['created_at'][:10]}) {it['content']}")
        lines.append("")
    return {"markdown": "\n".join(lines), "total": len(rows)}


# -------------------- Static PWA Frontend --------------------

STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/manifest.json")
def pwa_manifest():
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
def pwa_sw():
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/filho")
def serve_child_portal():
    if is_cloud_sync_enabled():
        return {"status": "ok"}
    return FileResponse(STATIC_DIR / "filho.html")


@app.get("/")
def serve_index():
    if is_cloud_sync_enabled():
        return {"status": "ok"}
    return FileResponse(STATIC_DIR / "index.html")
