"""
Sincronizacao automatica e persistente do banco SQLite (e biblioteca de treinos)
com um Dataset PRIVADO gratuito no Hugging Face Hub.
- So ativa quando HF_TOKEN e HF_DB_REPO estao definidos nas variaveis de ambiente.
- Usa sqlite3.backup() para gerar snapshots consistentes (zero risco de corrupcao).
"""

import hashlib
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

from database import DB_PATH, TRAINING_LIBRARY_DIR

_last_db_sha: str = ""
_synced_library_files: set[str] = set()
_stop_event = threading.Event()
_sync_thread: threading.Thread | None = None
_sync_lock = threading.Lock()
_immediate_timer: threading.Timer | None = None


def is_cloud_sync_enabled() -> bool:
    return bool(os.environ.get("HF_TOKEN", "").strip() and os.environ.get("HF_DB_REPO", "").strip())


def _get_hf_api():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    return HfApi(token=token), os.environ.get("HF_DB_REPO", "").strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_from_cloud_if_configured():
    """Restaura guardiao.db e training_library do Dataset privado antes do init_db()."""
    global _last_db_sha
    if not is_cloud_sync_enabled():
        return
    try:
        from huggingface_hub import hf_hub_download

        api, repo_id = _get_hf_api()
        token = os.environ.get("HF_TOKEN", "").strip()
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        if "guardiao.db" in files:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename="guardiao.db",
                repo_type="dataset",
                token=token,
                force_download=True,
            )
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            DB_PATH.write_bytes(Path(downloaded).read_bytes())
            _last_db_sha = _sha256_file(DB_PATH)
            print(f"[cloud_sync] guardiao.db restaurado de {repo_id} ({DB_PATH.stat().st_size} bytes)")

        for rf in files:
            if rf.startswith("training_library/") and rf.count("/") == 1:
                fname = rf.split("/", 1)[1]
                target = TRAINING_LIBRARY_DIR / fname
                if not target.exists():
                    downloaded = hf_hub_download(
                        repo_id=repo_id,
                        filename=rf,
                        repo_type="dataset",
                        token=token,
                    )
                    target.write_bytes(Path(downloaded).read_bytes())
                _synced_library_files.add(fname)
    except Exception as exc:
        print(f"[cloud_sync] Aviso ao restaurar do dataset privado: {exc}")


def sync_to_cloud_once(force: bool = False):
    """Cria snapshot atomico do SQLite via sqlite3.backup() e envia se houver mudancas."""
    global _last_db_sha
    if not is_cloud_sync_enabled() or not DB_PATH.exists():
        return
    if not _sync_lock.acquire(blocking=False):
        return
    tmp_path = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix="guardiao_snap_", suffix=".db")
        os.close(fd)
        tmp_path = Path(tmp_name)

        src = sqlite3.connect(str(DB_PATH), timeout=15)
        dst = sqlite3.connect(str(tmp_path))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        sha = _sha256_file(tmp_path)
        api, repo_id = _get_hf_api()

        if force or sha != _last_db_sha:
            api.upload_file(
                path_or_fileobj=str(tmp_path),
                path_in_repo="guardiao.db",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message="Sync automatico guardiao.db",
            )
            _last_db_sha = sha
            print(f"[cloud_sync] guardiao.db sincronizado ({tmp_path.stat().st_size} bytes)")

        if TRAINING_LIBRARY_DIR.exists():
            for entry in TRAINING_LIBRARY_DIR.iterdir():
                if entry.is_file() and entry.name not in _synced_library_files:
                    api.upload_file(
                        path_or_fileobj=str(entry),
                        path_in_repo=f"training_library/{entry.name}",
                        repo_id=repo_id,
                        repo_type="dataset",
                        commit_message=f"Sync treino {entry.name}",
                    )
                    _synced_library_files.add(entry.name)
    except Exception as exc:
        print(f"[cloud_sync] Aviso ao sincronizar para nuvem: {exc}")
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        _sync_lock.release()


def trigger_immediate_cloud_sync(delay_seconds: float = 3.0):
    """Agenda um sync imediato (com debounce de 3s) apos aprovacoes ou mudancas importantes do pai."""
    global _immediate_timer
    if not is_cloud_sync_enabled():
        return
    if _immediate_timer is not None:
        _immediate_timer.cancel()
    _immediate_timer = threading.Timer(delay_seconds, lambda: sync_to_cloud_once(force=False))
    _immediate_timer.daemon = True
    _immediate_timer.start()


def start_background_sync(interval_seconds: int = 60):
    global _sync_thread
    if not is_cloud_sync_enabled():
        return
    if _sync_thread and _sync_thread.is_alive():
        return

    def _loop():
        while not _stop_event.wait(interval_seconds):
            sync_to_cloud_once(force=False)

    _sync_thread = threading.Thread(target=_loop, daemon=True, name="guardiao-cloud-sync")
    _sync_thread.start()


def stop_and_flush_sync():
    if not is_cloud_sync_enabled():
        return
    _stop_event.set()
    sync_to_cloud_once(force=False)
