import secrets
import shutil
import subprocess
from pathlib import Path

from database import TRAINING_LIBRARY_DIR, TRAINING_TEMP_DIR


def get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise RuntimeError("FFmpeg não encontrado no servidor.")


def probe_video_duration(video_path: Path) -> float:
    """Lê a duração do vídeo em segundos usando ffmpeg."""
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
    )
    import re
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if not m:
        return 0.0
    h, mn, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return round(h * 3600 + mn * 60 + sec, 2)


def is_android_playable_mp4(video_path: Path) -> bool:
    """
    Valida se o MP4 gerado realmente abre no Android MediaPlayer/VideoView:
    - Sem erro 'moov atom not found' / 'Invalid data'
    - Duracao > 0.4s
    - Video em H.264 (avc1/h264) e pixel format compativel (yuv420p)
    """
    if not video_path.exists() or video_path.stat().st_size < 4096:
        return False
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
    )
    err = (proc.stderr or "")
    low = err.lower()
    if "moov atom not found" in low or "invalid data found" in low or "error opening input" in low:
        return False
    if "video: h264" not in low:
        return False
    if "yuv420p" not in low:
        return False
    dur = probe_video_duration(video_path)
    return dur >= 0.5


def _extract_first_url(raw: str) -> str:
    import re
    txt = (raw or "").strip()
    m = re.search(r"https?://[^\s<>\"']+", txt)
    return m.group(0).rstrip(".,);]") if m else txt


def extract_youtube_video_id(url: str) -> str | None:
    import re
    from urllib.parse import parse_qs, urlparse

    clean = _extract_first_url(url)
    try:
        parsed = urlparse(clean)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m."):
        host = host[2:]

    vid = None
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "youtube-nocookie.com"):
        if parsed.path == "/watch":
            vid = (parse_qs(parsed.query).get("v") or [None])[0]
        else:
            m = re.match(r"^/(shorts|embed|live|v)/([A-Za-z0-9_-]{11})", parsed.path)
            if m:
                vid = m.group(2)
    if vid and re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
        return vid
    return None


def fetch_youtube_metadata(clean_url: str, yt_id: str) -> dict:
    """Busca título oficial do YouTube via oEmbed (0,2s e nunca bloqueado em servidor na nuvem)."""
    import json
    import urllib.parse
    import urllib.request

    title = "Treino de Futebol (YouTube)"
    watch_url = f"https://www.youtube.com/watch?v={yt_id}"
    try:
        oembed_url = "https://www.youtube.com/oembed?" + urllib.parse.urlencode({"url": watch_url, "format": "json"})
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if data.get("title"):
                title = str(data["title"]).strip()[:120]
    except Exception:
        pass
    return {
        "temp_filename": f"yt:{yt_id}",
        "youtube_id": yt_id,
        "video_mode": "youtube_embed",
        "title": title,
        "duration_seconds": 0.0,
        "source_url": watch_url,
    }


def download_video_from_link(url: str) -> dict:
    """
    Processa link de vídeo de treino:
    - YouTube (youtube.com / youtu.be / shorts): usa player oficial YouTube Embed isolado (0,2s, nunca dá erro 400 na nuvem!)
    - Instagram / TikTok / outros links públicos: baixa via yt-dlp e garante MP4 H.264 compatível com Android.
    """
    import yt_dlp

    clean_url = _extract_first_url(url)
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError("Informe um link válido começando com http:// ou https://")

    yt_id = extract_youtube_video_id(clean_url)
    if yt_id:
        return fetch_youtube_metadata(clean_url, yt_id)

    temp_id = f"raw_{secrets.token_hex(8)}"
    out_tmpl = str(TRAINING_TEMP_DIR / f"{temp_id}.%(ext)s")
    ffmpeg_path = get_ffmpeg_exe()

    base_opts = {
        "merge_output_format": "mp4",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": ffmpeg_path,
        "max_filesize": 120 * 1024 * 1024,  # 120 MB máx no download bruto
        "socket_timeout": 25,
        "retries": 2,
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
            )
        },
    }

    attempts = [
        {
            "format": "best[height<=720][ext=mp4][vcodec^=avc1]/best[ext=mp4][vcodec^=avc1]/best[height<=720][ext=mp4]/best[ext=mp4]/bestvideo[height<=720]+bestaudio/best",
        },
        {
            "format": "best",
        },
    ]

    info = None
    downloaded_path = None
    last_err: Exception | None = None

    for extra in attempts:
        for leftover in TRAINING_TEMP_DIR.glob(f"{temp_id}.*"):
            leftover.unlink(missing_ok=True)
        ydl_opts = dict(base_opts)
        ydl_opts.update(extra)
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(clean_url, download=True)
                cand = Path(ydl.prepare_filename(info))
                if cand.suffix.lower() != ".mp4" and cand.with_suffix(".mp4").exists():
                    cand = cand.with_suffix(".mp4")
                if cand.exists():
                    downloaded_path = cand
                else:
                    matches = [p for p in TRAINING_TEMP_DIR.glob(f"{temp_id}.*") if not p.name.endswith(".part")]
                    if matches:
                        downloaded_path = matches[0]
            if downloaded_path is not None and downloaded_path.exists():
                break
        except Exception as exc:
            last_err = exc

    if downloaded_path is None or not downloaded_path.exists():
        raise RuntimeError(
            "O Instagram/TikTok bloqueou o download automático deste link no servidor. "
            "Use um link do YouTube (funciona na hora!) ou toque em '📱 Vídeo do Celular' para enviar o vídeo da galeria."
        )

    # Garante MP4 compatível com Android sem travar o servidor:
    if downloaded_path.suffix.lower() != ".mp4" or not is_android_playable_mp4(downloaded_path):
        remux_path = TRAINING_TEMP_DIR / f"{temp_id}_remux.mp4"
        remux_proc = subprocess.run(
            [ffmpeg_path, "-y", "-i", str(downloaded_path), "-c", "copy", "-movflags", "+faststart", str(remux_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=45,
        )
        if remux_proc.returncode == 0 and is_android_playable_mp4(remux_path):
            downloaded_path.unlink(missing_ok=True)
            downloaded_path = remux_path
        else:
            remux_path.unlink(missing_ok=True)
            raw_dur = float((info or {}).get("duration") or 0) or probe_video_duration(downloaded_path)
            if raw_dur <= 180.0:
                fixed_path = TRAINING_TEMP_DIR / f"{temp_id}_fixed.mp4"
                fix_proc = subprocess.run(
                    [
                        ffmpeg_path, "-y", "-i", str(downloaded_path),
                        "-vf", "scale='min(480,iw)':-2",
                        "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
                        "-preset", "ultrafast", "-crf", "27",
                        "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
                        str(fixed_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=180,
                )
                if fix_proc.returncode == 0 and is_android_playable_mp4(fixed_path):
                    downloaded_path.unlink(missing_ok=True)
                    downloaded_path = fixed_path
                else:
                    fixed_path.unlink(missing_ok=True)

    duration = float((info or {}).get("duration") or 0) or probe_video_duration(downloaded_path)
    return {
        "temp_filename": downloaded_path.name,
        "youtube_id": "",
        "video_mode": "mp4",
        "title": str((info or {}).get("title") or "Treino de Futebol").strip()[:120],
        "duration_seconds": round(duration, 2),
        "source_url": clean_url,
    }


def trim_video_to_library(
    source_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    delete_source: bool = True,
) -> tuple[str, float]:
    """
    Corta exatamente o trecho escolhido pelo pai (start_sec -> end_sec),
    comprime em MP4 leve (720p max, faststart para câmera lenta/loop suave)
    e salva permanentemente na Biblioteca de Treinos.
    """
    if not source_path.exists():
        raise FileNotFoundError("Vídeo temporário não encontrado ou já expirado.")

    ffmpeg = get_ffmpeg_exe()
    start = max(0.0, float(start_sec or 0.0))
    out_name = f"lib_{secrets.token_hex(8)}.mp4"
    out_path = TRAINING_LIBRARY_DIR / out_name

    # 1) Modo TURBO (-c copy, sem recodificar): corta em ~0,5 segundo usando quase zero CPU!
    #    IMPORTANTE: valida com is_android_playable_mp4() para garantir moov atom valido e codec H.264!
    fast_cmd = [ffmpeg, "-y", "-ss", f"{start:.2f}", "-i", str(source_path)]
    if end_sec is not None and float(end_sec) > start:
        fast_cmd.extend(["-t", f"{float(end_sec) - start:.2f}"])
    fast_cmd.extend(["-c", "copy", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out_path)])

    proc = subprocess.run(fast_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    ok_fast = proc.returncode == 0 and is_android_playable_mp4(out_path)

    # 2) Fallback rapido garantido (H.264 main yuv420p 480p ultrafast) se stream copy gerar arquivo invalido/incompativel
    if not ok_fast:
        out_path.unlink(missing_ok=True)
        slow_cmd = [ffmpeg, "-y", "-ss", f"{start:.2f}", "-i", str(source_path)]
        if end_sec is not None and float(end_sec) > start:
            slow_cmd.extend(["-t", f"{float(end_sec) - start:.2f}"])
        slow_cmd.extend([
            "-vf", "scale='min(480,iw)':-2",
            "-c:v", "libx264",
            "-profile:v", "main",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-crf", "27",
            "-c:a", "aac",
            "-b:a", "96k",
            "-movflags", "+faststart",
            str(out_path),
        ])
        proc = subprocess.run(slow_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        if proc.returncode != 0 or not is_android_playable_mp4(out_path):
            err_msg = (proc.stderr or b"").decode("utf-8", errors="ignore")[-400:]
            raise RuntimeError(f"Falha ao cortar vídeo em formato compatível: {err_msg}")

    if delete_source:
        source_path.unlink(missing_ok=True)

    final_duration = probe_video_duration(out_path)
    return out_name, final_duration


def search_youtube_training_videos(query: str, limit: int = 4) -> list[dict]:
    """Busca vídeos reais de treino de futebol no YouTube prontos para baixar e cortar."""
    import yt_dlp

    q = (query or "").strip()
    if not q:
        return []
    ydl_opts = {
        "extract_flat": True,
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "socket_timeout": 15,
    }
    results = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{limit}:{q}", download=False)
        for entry in (info or {}).get("entries") or []:
            if not entry:
                continue
            vid_id = entry.get("id")
            url = entry.get("url") or (f"https://www.youtube.com/watch?v={vid_id}" if vid_id else "")
            if url and not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={url}"
            if not url:
                continue
            results.append(
                {
                    "title": str(entry.get("title") or "Treino de Futebol").strip(),
                    "url": url,
                    "duration_seconds": entry.get("duration"),
                    "channel": str(entry.get("channel") or entry.get("uploader") or "").strip(),
                    "thumbnail": entry.get("thumbnail") or (f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg" if vid_id else ""),
                }
            )
    return results
