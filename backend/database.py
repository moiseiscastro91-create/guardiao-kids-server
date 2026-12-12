import hashlib
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GUARDIAO_DATA_DIR", str(BASE_DIR / "data")))
UPLOAD_DIR = DATA_DIR / "uploads"
TRAINING_LIBRARY_DIR = DATA_DIR / "training_library"
TRAINING_TEMP_DIR = DATA_DIR / "training_temp"
RELEASES_DIR = DATA_DIR / "releases"
DB_PATH = DATA_DIR / "guardiao.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_TEMP_DIR.mkdir(parents=True, exist_ok=True)
RELEASES_DIR.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_secret(secret: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def verify_secret(secret: str, stored: str) -> bool:
    try:
        salt, digest = stored.split("$", 1)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return secrets.compare_digest(candidate, digest)


def generate_pair_code() -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(alphabet) for _ in range(6))


@contextmanager
def get_conn():
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 10000")
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS parent_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                parent_name TEXT NOT NULL DEFAULT 'Pai/Mãe',
                pin_hash TEXT NOT NULL,
                emergency_pin TEXT NOT NULL DEFAULT '1234',
                monthly_min_hours INTEGER NOT NULL DEFAULT 25,
                monthly_max_hours INTEGER NOT NULL DEFAULT 50,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS parent_sessions (
                token TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS children (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                pair_code TEXT UNIQUE NOT NULL,
                device_token TEXT UNIQUE,
                device_model TEXT DEFAULT '',
                is_device_owner INTEGER NOT NULL DEFAULT 0,
                accessibility_enabled INTEGER NOT NULL DEFAULT 0,
                vpn_enabled INTEGER NOT NULL DEFAULT 0,
                remaining_seconds INTEGER NOT NULL DEFAULT 3600,
                daily_base_minutes INTEGER NOT NULL DEFAULT 60,
                is_punished INTEGER NOT NULL DEFAULT 0,
                punishment_reason TEXT NOT NULL DEFAULT '',
                punishment_until TEXT DEFAULT NULL,
                last_time_change_delta_min INTEGER NOT NULL DEFAULT 0,
                last_time_change_reason TEXT NOT NULL DEFAULT '',
                last_time_change_at TEXT DEFAULT NULL,
                block_adult_sites INTEGER NOT NULL DEFAULT 1,
                block_youtube_18 INTEGER NOT NULL DEFAULT 1,
                block_youtube_shorts INTEGER NOT NULL DEFAULT 1,
                block_short_videos_extra INTEGER NOT NULL DEFAULT 1,
                block_safesearch INTEGER NOT NULL DEFAULT 1,
                block_incognito_browsers INTEGER NOT NULL DEFAULT 1,
                custom_blocked_domains TEXT NOT NULL DEFAULT '',
                allowed_packages TEXT NOT NULL DEFAULT '',
                current_app TEXT NOT NULL DEFAULT '',
                battery_level INTEGER DEFAULT NULL,
                last_seen_at TEXT DEFAULT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id INTEGER DEFAULT NULL,
                assignment_mode TEXT NOT NULL DEFAULT 'single', -- single | house | duo
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                reward_minutes INTEGER NOT NULL DEFAULT 30,
                proof_type TEXT NOT NULL DEFAULT 'photo', -- none | photo | video
                require_photo INTEGER NOT NULL DEFAULT 1,
                require_before_approval INTEGER NOT NULL DEFAULT 0,
                repeat_rule TEXT NOT NULL DEFAULT 'daily', -- once | daily | weekdays | custom
                repeat_days TEXT NOT NULL DEFAULT '',
                is_repeatable INTEGER NOT NULL DEFAULT 1,
                is_active INTEGER NOT NULL DEFAULT 1,
                reserved_by_child_id INTEGER DEFAULT NULL,
                reserved_at TEXT DEFAULT NULL,
                reservation_timeout_minutes INTEGER NOT NULL DEFAULT 60,
                balance_override_until TEXT DEFAULT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE,
                FOREIGN KEY (reserved_by_child_id) REFERENCES children(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS task_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                child_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'after_pending',
                -- before_pending | in_progress | before_rejected | after_pending | approved | rejected_redo | rejected_cancelled
                child_note TEXT NOT NULL DEFAULT '',
                photo_filename TEXT DEFAULT NULL,
                before_media_filename TEXT DEFAULT NULL,
                before_media_type TEXT DEFAULT NULL,
                after_media_filename TEXT DEFAULT NULL,
                after_media_type TEXT DEFAULT NULL,
                parent_audio_filename TEXT DEFAULT NULL,
                requested_minutes INTEGER NOT NULL,
                approved_minutes_before INTEGER DEFAULT NULL,
                awarded_minutes INTEGER DEFAULT NULL,
                parent_feedback TEXT NOT NULL DEFAULT '',
                is_duo INTEGER NOT NULL DEFAULT 0,
                before_submitted_at TEXT DEFAULT NULL,
                before_reviewed_at TEXT DEFAULT NULL,
                submitted_at TEXT NOT NULL,
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                delta_seconds INTEGER NOT NULL DEFAULT 0,
                details TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ai_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                provider TEXT NOT NULL DEFAULT 'auto', -- auto | gemini | ollama | openai_compat | offline
                gemini_api_key TEXT NOT NULL DEFAULT '',
                gemini_model TEXT NOT NULL DEFAULT 'gemini-3.5-flash-lite',
                ollama_url TEXT NOT NULL DEFAULT 'http://127.0.0.1:11434',
                ollama_model TEXT NOT NULL DEFAULT 'llama3.2',
                openai_base_url TEXT NOT NULL DEFAULT 'https://api.groq.com/openai/v1',
                openai_api_key TEXT NOT NULL DEFAULT '',
                openai_model TEXT NOT NULL DEFAULT 'llama-3.3-70b-versatile',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS quizzes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                subject TEXT NOT NULL,
                grade_level TEXT NOT NULL DEFAULT '5º ano',
                topic TEXT NOT NULL DEFAULT '',
                question_count INTEGER NOT NULL DEFAULT 15,
                question_format TEXT NOT NULL DEFAULT 'mixed', -- mixed | multiple_choice | open
                reward_minutes INTEGER NOT NULL DEFAULT 30,
                min_accuracy_pct INTEGER NOT NULL DEFAULT 70,
                questions_json TEXT NOT NULL,
                difficulty TEXT NOT NULL DEFAULT 'medium', -- easy | medium | hard
                reading_passage TEXT NOT NULL DEFAULT '',
                source_photo_used INTEGER NOT NULL DEFAULT 0,
                ai_provider_used TEXT NOT NULL DEFAULT 'offline',
                publish_status TEXT NOT NULL DEFAULT 'draft', -- draft | published
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL,
                child_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending_review', -- pending_review | approved | rejected
                answers_json TEXT NOT NULL,
                grading_json TEXT NOT NULL,
                correct_count INTEGER NOT NULL DEFAULT 0,
                total_count INTEGER NOT NULL DEFAULT 0,
                accuracy_pct REAL NOT NULL DEFAULT 0.0,
                ai_summary TEXT NOT NULL DEFAULT '',
                requested_minutes INTEGER NOT NULL DEFAULT 0,
                awarded_minutes INTEGER DEFAULT NULL,
                parent_feedback TEXT NOT NULL DEFAULT '',
                parent_audio_filename TEXT DEFAULT NULL,
                ai_grader_used TEXT NOT NULL DEFAULT 'offline',
                submitted_at TEXT NOT NULL,
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS writing_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id INTEGER NOT NULL,
                mode TEXT NOT NULL DEFAULT 'composition', -- composition | copy
                theme TEXT NOT NULL,
                reference_text TEXT NOT NULL DEFAULT '',
                min_lines INTEGER NOT NULL DEFAULT 10,
                reward_minutes INTEGER NOT NULL DEFAULT 25,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS writing_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                writing_task_id INTEGER NOT NULL,
                child_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected
                photo_filename TEXT DEFAULT NULL,
                child_note TEXT NOT NULL DEFAULT '',
                requested_minutes INTEGER NOT NULL DEFAULT 25,
                awarded_minutes INTEGER DEFAULT NULL,
                parent_feedback TEXT NOT NULL DEFAULT '',
                parent_audio_filename TEXT DEFAULT NULL,
                submitted_at TEXT NOT NULL,
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (writing_task_id) REFERENCES writing_tasks(id) ON DELETE CASCADE,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                total_pages INTEGER NOT NULL DEFAULT 50,
                current_page INTEGER NOT NULL DEFAULT 0,
                minutes_per_session INTEGER NOT NULL DEFAULT 15,
                completion_bonus_minutes INTEGER NOT NULL DEFAULT 45,
                verification_questions_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'reading', -- reading | completed
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS book_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id INTEGER NOT NULL,
                child_id INTEGER NOT NULL,
                entry_type TEXT NOT NULL DEFAULT 'progress', -- progress | final_summary
                from_page INTEGER NOT NULL DEFAULT 0,
                to_page INTEGER NOT NULL DEFAULT 0,
                summary_text TEXT NOT NULL DEFAULT '',
                audio_filename TEXT DEFAULT NULL,
                qa_answers_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected
                requested_minutes INTEGER NOT NULL DEFAULT 15,
                awarded_minutes INTEGER DEFAULT NULL,
                parent_feedback TEXT NOT NULL DEFAULT '',
                parent_audio_filename TEXT DEFAULT NULL,
                submitted_at TEXT NOT NULL,
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS training_library (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT '',
                video_filename TEXT NOT NULL,
                duration_seconds REAL NOT NULL DEFAULT 0,
                trim_start_sec REAL NOT NULL DEFAULT 0,
                trim_end_sec REAL DEFAULT NULL,
                default_goal TEXT NOT NULL DEFAULT '',
                default_reward_minutes INTEGER NOT NULL DEFAULT 30,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trainings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                library_id INTEGER NOT NULL,
                child_id INTEGER DEFAULT NULL,
                assignment_mode TEXT NOT NULL DEFAULT 'single', -- single | duo
                title TEXT NOT NULL,
                goal_text TEXT NOT NULL DEFAULT '',
                reward_minutes INTEGER NOT NULL DEFAULT 30,
                allow_slowmo_loop INTEGER NOT NULL DEFAULT 1,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (library_id) REFERENCES training_library(id) ON DELETE CASCADE,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS training_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                training_id INTEGER NOT NULL,
                child_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected
                child_note TEXT NOT NULL DEFAULT '',
                video_filename TEXT DEFAULT NULL,
                duration_seconds REAL DEFAULT NULL,
                requested_minutes INTEGER NOT NULL DEFAULT 30,
                awarded_minutes INTEGER DEFAULT NULL,
                parent_feedback TEXT NOT NULL DEFAULT '',
                parent_audio_filename TEXT DEFAULT NULL,
                is_duo INTEGER NOT NULL DEFAULT 0,
                submitted_at TEXT NOT NULL,
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (training_id) REFERENCES trainings(id) ON DELETE CASCADE,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS tamper_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id INTEGER NOT NULL,
                alert_type TEXT NOT NULL, -- settings_attempt | incognito_attempt | accessibility_off | vpn_off
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS app_releases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                app_target TEXT NOT NULL DEFAULT 'child', -- child | parent
                version_code INTEGER NOT NULL,
                version_name TEXT NOT NULL,
                apk_filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                release_notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS improvement_ideas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_app TEXT NOT NULL DEFAULT 'parent', -- parent | child | both
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', -- pending | done
                created_at TEXT NOT NULL,
                done_at TEXT DEFAULT NULL
            );
            """
        )

        existing = conn.execute("SELECT id FROM parent_settings WHERE id = 1").fetchone()
        if not existing:
            default_pin = os.environ.get("GUARDIAO_DEFAULT_PIN", "1234")
            conn.execute(
                "INSERT INTO parent_settings (id, parent_name, pin_hash, emergency_pin, created_at) VALUES (1, ?, ?, ?, ?)",
                ("Responsável", hash_secret(default_pin), default_pin, utc_now_iso()),
            )

        existing_ai = conn.execute("SELECT id FROM ai_settings WHERE id = 1").fetchone()
        if not existing_ai:
            env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
            conn.execute(
                "INSERT INTO ai_settings (id, provider, gemini_api_key, gemini_model, updated_at) VALUES (1, 'auto', ?, 'gemini-3.5-flash-lite', ?)",
                (env_gemini, utc_now_iso()),
            )
        else:
            conn.execute(
                "UPDATE ai_settings SET gemini_model = 'gemini-3.5-flash-lite' WHERE id = 1 AND gemini_model IN ('gemini-2.5-flash', 'gemini-2.0-flash', '')"
            )
            env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
            if env_gemini:
                conn.execute(
                    "UPDATE ai_settings SET gemini_api_key = ? WHERE id = 1 AND (gemini_api_key IS NULL OR gemini_api_key = '')",
                    (env_gemini,),
                )

        # Migração segura para bancos existentes (quizzes e quiz_attempts)
        quiz_cols = [r["name"] for r in conn.execute("PRAGMA table_info(quizzes)").fetchall()]
        if "publish_status" not in quiz_cols:
            conn.execute("ALTER TABLE quizzes ADD COLUMN publish_status TEXT NOT NULL DEFAULT 'published'")
        if "difficulty" not in quiz_cols:
            conn.execute("ALTER TABLE quizzes ADD COLUMN difficulty TEXT NOT NULL DEFAULT 'medium'")
        if "reading_passage" not in quiz_cols:
            conn.execute("ALTER TABLE quizzes ADD COLUMN reading_passage TEXT NOT NULL DEFAULT ''")
        if "source_photo_used" not in quiz_cols:
            conn.execute("ALTER TABLE quizzes ADD COLUMN source_photo_used INTEGER NOT NULL DEFAULT 0")

        att_cols = [r["name"] for r in conn.execute("PRAGMA table_info(quiz_attempts)").fetchall()]
        if "parent_audio_filename" not in att_cols:
            conn.execute("ALTER TABLE quiz_attempts ADD COLUMN parent_audio_filename TEXT DEFAULT NULL")

        child_cols = [r["name"] for r in conn.execute("PRAGMA table_info(children)").fetchall()]
        if "block_safesearch" not in child_cols:
            conn.execute("ALTER TABLE children ADD COLUMN block_safesearch INTEGER NOT NULL DEFAULT 1")
        if "block_incognito_browsers" not in child_cols:
            conn.execute("ALTER TABLE children ADD COLUMN block_incognito_browsers INTEGER NOT NULL DEFAULT 1")
        if "punishment_until" not in child_cols:
            conn.execute("ALTER TABLE children ADD COLUMN punishment_until TEXT DEFAULT NULL")
        if "last_time_change_delta_min" not in child_cols:
            conn.execute("ALTER TABLE children ADD COLUMN last_time_change_delta_min INTEGER NOT NULL DEFAULT 0")
        if "last_time_change_reason" not in child_cols:
            conn.execute("ALTER TABLE children ADD COLUMN last_time_change_reason TEXT NOT NULL DEFAULT ''")
        if "last_time_change_at" not in child_cols:
            conn.execute("ALTER TABLE children ADD COLUMN last_time_change_at TEXT DEFAULT NULL")

        ps_cols = [r["name"] for r in conn.execute("PRAGMA table_info(parent_settings)").fetchall()]
        if "monthly_min_hours" not in ps_cols:
            conn.execute("ALTER TABLE parent_settings ADD COLUMN monthly_min_hours INTEGER NOT NULL DEFAULT 25")
        if "monthly_max_hours" not in ps_cols:
            conn.execute("ALTER TABLE parent_settings ADD COLUMN monthly_max_hours INTEGER NOT NULL DEFAULT 50")

        t_cols2 = [r["name"] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()]
        if "balance_override_until" not in t_cols2:
            conn.execute("ALTER TABLE tasks ADD COLUMN balance_override_until TEXT DEFAULT NULL")
        if "before_photo_instructions" not in t_cols2:
            conn.execute("ALTER TABLE tasks ADD COLUMN before_photo_instructions TEXT NOT NULL DEFAULT ''")
        if "after_photo_instructions" not in t_cols2:
            conn.execute("ALTER TABLE tasks ADD COLUMN after_photo_instructions TEXT NOT NULL DEFAULT ''")

        b_cols = [r["name"] for r in conn.execute("PRAGMA table_info(books)").fetchall()]
        if "cover_photo_filename" not in b_cols:
            conn.execute("ALTER TABLE books ADD COLUMN cover_photo_filename TEXT DEFAULT NULL")
        if "instructions" not in b_cols:
            conn.execute("ALTER TABLE books ADD COLUMN instructions TEXT NOT NULL DEFAULT ''")
        if "media_type" not in b_cols:
            conn.execute("ALTER TABLE books ADD COLUMN media_type TEXT NOT NULL DEFAULT 'book'")
        if "qa_bonus_minutes" not in b_cols:
            conn.execute("ALTER TABLE books ADD COLUMN qa_bonus_minutes INTEGER NOT NULL DEFAULT 60")

        bl_cols = [r["name"] for r in conn.execute("PRAGMA table_info(book_logs)").fetchall()]
        if "qa_bonus_requested" not in bl_cols:
            conn.execute("ALTER TABLE book_logs ADD COLUMN qa_bonus_requested INTEGER NOT NULL DEFAULT 0")
        if "qa_audio_filenames_json" not in bl_cols:
            conn.execute("ALTER TABLE book_logs ADD COLUMN qa_audio_filenames_json TEXT NOT NULL DEFAULT '[]'")

        # Migração segura de tasks (permite child_id NULL para Tarefa da Casa / Dupla)
        task_cols = [r["name"] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()]
        if "assignment_mode" not in task_cols:
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.executescript(
                """
                CREATE TABLE tasks_v2 (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    child_id INTEGER DEFAULT NULL,
                    assignment_mode TEXT NOT NULL DEFAULT 'single',
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    reward_minutes INTEGER NOT NULL DEFAULT 30,
                    proof_type TEXT NOT NULL DEFAULT 'photo',
                    require_photo INTEGER NOT NULL DEFAULT 1,
                    require_before_approval INTEGER NOT NULL DEFAULT 0,
                    repeat_rule TEXT NOT NULL DEFAULT 'daily',
                    repeat_days TEXT NOT NULL DEFAULT '',
                    is_repeatable INTEGER NOT NULL DEFAULT 1,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    reserved_by_child_id INTEGER DEFAULT NULL,
                    reserved_at TEXT DEFAULT NULL,
                    reservation_timeout_minutes INTEGER NOT NULL DEFAULT 60,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (child_id) REFERENCES children(id) ON DELETE CASCADE,
                    FOREIGN KEY (reserved_by_child_id) REFERENCES children(id) ON DELETE SET NULL
                );
                INSERT INTO tasks_v2 (
                    id, child_id, assignment_mode, title, description, reward_minutes,
                    proof_type, require_photo, require_before_approval, repeat_rule,
                    repeat_days, is_repeatable, is_active, created_at, updated_at
                )
                SELECT
                    id, child_id, 'single', title, description, reward_minutes,
                    CASE WHEN require_photo = 1 THEN 'photo' ELSE 'none' END,
                    require_photo, 0,
                    CASE WHEN is_repeatable = 1 THEN 'daily' ELSE 'once' END,
                    '', is_repeatable, is_active, created_at, updated_at
                FROM tasks;
                DROP TABLE tasks;
                ALTER TABLE tasks_v2 RENAME TO tasks;
                """
            )
            conn.execute("PRAGMA foreign_keys = ON")

        # Migração segura de task_submissions (Antes/Depois, Vídeo, Áudio do pai, Dupla)
        sub_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_submissions)").fetchall()]
        sub_migrations = [
            ("before_media_filename", "TEXT DEFAULT NULL"),
            ("before_media_type", "TEXT DEFAULT NULL"),
            ("after_media_filename", "TEXT DEFAULT NULL"),
            ("after_media_type", "TEXT DEFAULT NULL"),
            ("parent_audio_filename", "TEXT DEFAULT NULL"),
            ("approved_minutes_before", "INTEGER DEFAULT NULL"),
            ("is_duo", "INTEGER NOT NULL DEFAULT 0"),
            ("before_submitted_at", "TEXT DEFAULT NULL"),
            ("before_reviewed_at", "TEXT DEFAULT NULL"),
        ]
        for col_name, col_def in sub_migrations:
            if col_name not in sub_cols:
                conn.execute(f"ALTER TABLE task_submissions ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "UPDATE task_submissions SET after_media_filename = photo_filename, after_media_type = 'photo' "
            "WHERE photo_filename IS NOT NULL AND after_media_filename IS NULL"
        )
        conn.execute("UPDATE task_submissions SET status = 'after_pending' WHERE status = 'pending'")


def delete_upload_safe(filename: str | None):
    if not filename:
        return
    try:
        target = UPLOAD_DIR / Path(filename).name
        if target.exists() and target.is_file():
            target.unlink()
    except OSError:
        pass


def delete_library_video_safe(filename: str | None):
    if not filename:
        return
    try:
        target = TRAINING_LIBRARY_DIR / Path(filename).name
        if target.exists() and target.is_file():
            target.unlink()
    except OSError:
        pass


def cleanup_old_uploads(max_age_days: int = 3):
    cutoff = datetime.now(timezone.utc).timestamp() - (max_age_days * 86400)
    temp_cutoff = datetime.now(timezone.utc).timestamp() - 3600 * 6  # temporários de corte: 6h
    try:
        for entry in UPLOAD_DIR.iterdir():
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
        for entry in TRAINING_TEMP_DIR.iterdir():
            if entry.is_file() and entry.stat().st_mtime < temp_cutoff:
                entry.unlink(missing_ok=True)
    except OSError:
        pass
