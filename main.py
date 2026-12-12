from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel
import yt_dlp

app = FastAPI()

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _get_app_base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _get_ui_bundle_dir() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def _get_user_data_dir() -> str:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return os.path.join(local_app_data, "ClipStudio")
    return os.path.join(os.path.expanduser("~"), ".clipstudio")


BASE_DIR = _get_app_base_dir()
UI_DIR = _get_ui_bundle_dir()
USER_DATA_DIR = _get_user_data_dir()


def _ensure_bundled_node_in_path():
    candidates = [
        os.path.join(UI_DIR, "node.exe"),
        os.path.join(BASE_DIR, "node.exe"),
        os.path.join(BASE_DIR, "nodejs", "node.exe"),
        r"C:\Program Files\nodejs\node.exe",
    ]
    for node_exe in candidates:
        if node_exe and os.path.exists(node_exe):
            node_dir = os.path.dirname(node_exe)
            cur_path = os.environ.get("PATH", "")
            if node_dir.lower() not in cur_path.lower():
                os.environ["PATH"] = node_dir + os.pathsep + cur_path
            break


_ensure_bundled_node_in_path()

OUTPUT_BASE_DIR = os.path.join(BASE_DIR, "outputs")
ALL_CLIPS_DIR = os.path.join(OUTPUT_BASE_DIR, "all_clips")
PREVIEWS_DIR = os.path.join(OUTPUT_BASE_DIR, "previews")
SOURCES_DIR = os.path.join(OUTPUT_BASE_DIR, "_sources")

os.makedirs(ALL_CLIPS_DIR, exist_ok=True)
os.makedirs(PREVIEWS_DIR, exist_ok=True)
os.makedirs(SOURCES_DIR, exist_ok=True)
os.makedirs(USER_DATA_DIR, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=OUTPUT_BASE_DIR), name="outputs")


@app.get("/logo.png")
def serve_logo():
    for candidate in [
        os.path.join(UI_DIR, "logo.png"),
        os.path.join(BASE_DIR, "logo.png"),
    ]:
        if os.path.exists(candidate):
            return FileResponse(candidate, media_type="image/png")
    raise HTTPException(status_code=404, detail="Logo not found")


_whisper_model_instance: WhisperModel | None = None
_whisper_lock = threading.Lock()


def _get_whisper_model() -> WhisperModel:
    global _whisper_model_instance
    if _whisper_model_instance is None:
        with _whisper_lock:
            if _whisper_model_instance is None:
                _whisper_model_instance = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model_instance


MAX_CLIP_WORKERS = min(4, os.cpu_count() or 2)

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()

BADGE_JOBS: dict[str, dict] = {}
BADGE_JOBS_LOCK = threading.Lock()

DOWNLOAD_JOBS: dict[str, dict] = {}
DOWNLOAD_JOBS_LOCK = threading.Lock()


def _resolve_cookies_file() -> str | None:
    candidates = [
        os.path.join(USER_DATA_DIR, "cookies.txt"),
        os.path.join(BASE_DIR, "cookies.txt"),
        os.path.join(os.getcwd(), "cookies.txt"),
    ]
    for path in candidates:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
    return None


def _format_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--"
    sec = int(round(seconds))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    return f"{mins}m {rem}s"


def _init_job(job_id: str, url: str = ""):
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "url": url,
            "title": "",
            "active_stage": "queued",
            "download": {"percent": 0.0, "eta_sec": None, "eta_text": "--", "status": "Waiting"},
            "transcribe": {"percent": 0.0, "eta_sec": None, "eta_text": "--", "status": "Waiting"},
            "clips": {"percent": 0.0, "eta_sec": None, "eta_text": "--", "done": 0, "total": 0, "status": "Waiting"},
            "error": None,
        }


def _update_stage_progress(
    job_id: str,
    stage: str,
    percent: float,
    eta_sec: float | None = None,
    status: str | None = None,
    done: int | None = None,
    total: int | None = None,
    active_stage: str | None = None,
    title: str | None = None,
    error: str | None = None,
):
    pct = max(0.0, min(100.0, round(float(percent), 1)))
    with JOBS_LOCK:
        if job_id not in JOBS:
            return
        job = JOBS[job_id]
        if title is not None:
            job["title"] = title
        if active_stage is not None:
            job["active_stage"] = active_stage
        if error is not None:
            job["error"] = error

        sec_entry = job[stage]
        sec_entry["percent"] = pct
        sec_entry["eta_sec"] = round(eta_sec, 1) if eta_sec is not None else None
        sec_entry["eta_text"] = _format_eta(eta_sec) if pct < 100.0 else "0s"
        if status is not None:
            sec_entry["status"] = status
        if done is not None:
            sec_entry["done"] = done
        if total is not None:
            sec_entry["total"] = total


def _init_badge_job(badge_job_id: str, total: int):
    with BADGE_JOBS_LOCK:
        BADGE_JOBS[badge_job_id] = {
            "badge_job_id": badge_job_id,
            "done": 0,
            "total": total,
            "percent": 0.0,
            "eta_sec": None,
            "eta_text": "--",
            "status": f"0 / {total} clips",
            "completed": False,
            "error": None,
            "result": None,
        }


def _update_badge_job(
    badge_job_id: str,
    done: int,
    total: int,
    eta_sec: float | None = None,
    status: str | None = None,
    completed: bool = False,
    error: str | None = None,
    result: dict | None = None,
):
    pct = 100.0 if total <= 0 else max(0.0, min(100.0, round((done / total) * 100.0, 1)))
    with BADGE_JOBS_LOCK:
        if badge_job_id not in BADGE_JOBS:
            return
        entry = BADGE_JOBS[badge_job_id]
        entry["done"] = done
        entry["total"] = total
        entry["percent"] = pct
        entry["eta_sec"] = round(eta_sec, 1) if eta_sec is not None else None
        entry["eta_text"] = _format_eta(eta_sec) if pct < 100.0 else "0s"
        entry["status"] = status if status is not None else f"{done} / {total} clips"
        entry["completed"] = completed
        entry["error"] = error
        if result is not None:
            entry["result"] = result


def _init_download_job(dl_job_id: str, total: int):
    with DOWNLOAD_JOBS_LOCK:
        DOWNLOAD_JOBS[dl_job_id] = {
            "dl_job_id": dl_job_id,
            "done": 0,
            "total": total,
            "percent": 0.0,
            "eta_sec": None,
            "eta_text": "--",
            "status": f"0 / {total} saved",
            "completed": False,
            "error": None,
        }


def _update_download_job(
    dl_job_id: str,
    done: int,
    total: int,
    eta_sec: float | None = None,
    status: str | None = None,
    completed: bool = False,
    error: str | None = None,
):
    pct = 100.0 if total <= 0 else max(0.0, min(100.0, round((done / total) * 100.0, 1)))
    with DOWNLOAD_JOBS_LOCK:
        if dl_job_id not in DOWNLOAD_JOBS:
            return
        entry = DOWNLOAD_JOBS[dl_job_id]
        entry["done"] = done
        entry["total"] = total
        entry["percent"] = pct
        entry["eta_sec"] = round(eta_sec, 1) if eta_sec is not None else None
        entry["eta_text"] = _format_eta(eta_sec) if pct < 100.0 else "0s"
        entry["status"] = status if status is not None else f"{done} / {total} saved"
        entry["completed"] = completed
        entry["error"] = error


class PrepareRequest(BaseModel):
    url: str
    job_id: str | None = None
    min_clip_sec: float = 10.0
    max_clip_sec: float = 45.0
    max_clips: int = 10


class PrepareLocalRequest(BaseModel):
    file_path: str
    job_id: str | None = None
    min_clip_sec: float = 10.0
    max_clip_sec: float = 45.0
    max_clips: int = 10


class SaveCookiesRequest(BaseModel):
    cookies_content: str


class RenderClipsRequest(BaseModel):
    job_id: str
    webcam_x: float
    webcam_y: float
    webcam_w: float
    webcam_h: float
    max_clips: int = 10
    min_clip_sec: float = 10.0
    max_clip_sec: float = 45.0
    vertical_9_16: bool = True
    gameplay_video: str | None = None


class EditClipRequest(BaseModel):
    clip_filename: str
    badge_job_id: str | None = None
    trim_start: float = 0.0
    trim_end: float | None = None
    speed: float = 1.0
    volume: float = 1.0
    mute: bool = False
    flip_h: bool = False
    brightness: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    caption_enabled: bool = False
    caption_text: str = ""
    caption_y_pct: float = 0.78
    caption_size: int = 54
    caption_color: str = "yellow"
    anim_style: str = "none"
    anim_position: str = "bottom"
    anim_scale: str = "small"
    anim_start: float = 1.0
    anim_end: float = 5.0
    apply_to_all: bool = False
    all_clip_filenames: list[str] | None = None


class DownloadClipsRequest(BaseModel):
    clip_filenames: list[str]
    dl_job_id: str | None = None


def validate_webcam_box(
    x: float, y: float, w: float, h: float
) -> tuple[float, float, float, float]:
    if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError("वेबकॅम बॉक्सची मूल्ये 0.0 ते 1.0 दरम्यान असावीत.")
    if x + w > 1.0:
        w = 1.0 - x
    if y + h > 1.0:
        h = 1.0 - y
    return (x, y, w, h)


def save_preview_frame(video_path: str, preview_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("प्रीव्ह्यू फ्रेम वाचण्यासाठी व्हिडिओ उघडता आला नाही.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    if total_frames > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * 0.2))

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()

    cap.release()

    if not ok or frame is None:
        raise RuntimeError("प्रीव्ह्यू फ्रेम तयार होऊ शकली नाही.")

    cv2.imwrite(preview_path, frame)
    return {"width": width, "height": height}


def _find_source_video(job_id: str) -> str | None:
    for fname in os.listdir(SOURCES_DIR):
        if fname.startswith(f"{job_id}_source.") and not fname.endswith(
            (".part", ".ytdl", ".temp")
        ):
            return os.path.join(SOURCES_DIR, fname)
    return None


def _cleanup_source_video(job_id: str):
    for fname in os.listdir(SOURCES_DIR):
        if fname.startswith(f"{job_id}_source"):
            try:
                os.remove(os.path.join(SOURCES_DIR, fname))
            except OSError:
                pass


def _create_badge_png(
    out_png: str,
    text: str,
    bg_rgba: tuple[int, int, int, int],
    fg_rgba: tuple[int, int, int, int],
    font_size: int,
):
    font = None
    for fpath in [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\Nirmala.ttc",
    ]:
        if os.path.exists(fpath):
            try:
                font = ImageFont.truetype(fpath, font_size)
                break
            except OSError:
                pass
    if font is None:
        font = ImageFont.load_default()

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(10, bbox[2] - bbox[0])
    th = max(10, bbox[3] - bbox[1])

    pad_x = max(18, int(font_size * 0.55))
    pad_y = max(10, int(font_size * 0.35))
    w = tw + pad_x * 2
    h = th + pad_y * 2

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    radius = max(8, h // 4)
    d.rounded_rectangle([0, 0, w, h], radius=radius, fill=bg_rgba)
    d.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=fg_rgba)
    img.save(out_png)


def _format_ytdlp_error(err: Exception) -> str:
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(err)).strip()
    low = msg.lower()
    if "not a bot" in low or "sign in to confirm" in low or "challenge solving failed" in low:
        return (
            "YouTube ने bot-check / challenge लावला आहे. तुम्ही तुमची स्वतःची cookies.txt "
            "सेव्ह करू शकता किंवा थेट Local Video फाइल वापरून पुढे जाऊ शकता."
        )
    if "403" in low or "forbidden" in low:
        return (
            "YouTube कडून 403 Forbidden आला आहे. दुसऱ्या व्हिडिओ लिंकवर प्रयत्न करा "
            "किंवा थेट Local Video फाइल निवडा."
        )
    if "requested format is not available" in low:
        return (
            "या व्हिडिओसाठी उपलब्ध फॉरमॅट मिळाला नाही. दुसरा YouTube व्हिडिओ वापरून पहा "
            "किंवा थेट Local Video फाइल निवडा."
        )
    return msg


def _run_transcription_and_prepare_result(
    job_id: str,
    title: str,
    persistent_source: str,
    preview_name: str,
    frame_dims: dict,
    min_clip_sec: float,
    max_clip_sec: float,
    max_clips: int,
):
    _update_stage_progress(job_id, "transcribe", 1.0, status="Loading model & transcribing...", active_stage="transcribe")
    model = _get_whisper_model()
    segments_iter, whisper_info = model.transcribe(persistent_source)
    total_audio_sec = float(getattr(whisper_info, "duration", 0.0) or 0.0)
    transcribe_start = time.monotonic()

    transcript_segments = []
    for seg in segments_iter:
        seg_end = float(seg.end)
        transcript_segments.append(
            {
                "start": round(float(seg.start), 2),
                "end": round(seg_end, 2),
                "text": seg.text.strip(),
            }
        )
        if total_audio_sec > 0:
            pct = min(99.0, (seg_end / total_audio_sec) * 100.0)
            elapsed = time.monotonic() - transcribe_start
            rate = seg_end / elapsed if elapsed > 0.2 and seg_end > 0 else 0.0
            rem_audio = max(0.0, total_audio_sec - seg_end)
            eta = (rem_audio / rate) if rate > 0 else None
            _update_stage_progress(
                job_id,
                "transcribe",
                pct,
                eta_sec=eta,
                status=f"Transcribing ({pct:.1f}%)",
                active_stage="transcribe",
            )

    _update_stage_progress(
        job_id,
        "transcribe",
        100.0,
        eta_sec=0.0,
        status="Transcription completed",
        active_stage="ready_to_crop",
    )

    suggested_windows = build_clip_windows(
        transcript_segments,
        min_clip_sec=min_clip_sec,
        max_clip_sec=max_clip_sec,
        max_clips=max_clips,
    )

    return {
        "job_id": job_id,
        "title": title,
        "preview_url": f"/outputs/previews/{preview_name}",
        "frame_dimensions": frame_dims,
        "segments_count": len(transcript_segments),
        "transcript": transcript_segments,
        "suggested_windows": suggested_windows,
    }


def cut_clip_ffmpeg(
    input_video: str,
    output_video: str,
    start_sec: float,
    end_sec: float,
    webcam_box: tuple[float, float, float, float],
    vertical_9_16: bool = True,
    gameplay_video: str | None = None,
):
    duration = max(1.0, end_sec - start_sec)
    wx, wy, ww, wh = webcam_box

    if vertical_9_16:
        top_filter = (
            f"[0:v]crop=iw*{ww:.4f}:ih*{wh:.4f}:iw*{wx:.4f}:ih*{wy:.4f},"
            f"scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,setsar=1[top];"
        )

        has_custom_gameplay = bool(gameplay_video and os.path.exists(gameplay_video))
        bot_source = "[1:v]" if has_custom_gameplay else "[0:v]"
        bot_filter = (
            f"{bot_source}split=2[bg_raw][fg_raw];"
            f"[bg_raw]scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,boxblur=20:5,setsar=1[bg];"
            f"[fg_raw]scale=1080:960:force_original_aspect_ratio=decrease,setsar=1[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[bot];"
            f"[top][bot]vstack=inputs=2[vout]"
        )

        if has_custom_gameplay:
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                str(start_sec),
                "-t",
                str(duration),
                "-i",
                input_video,
                "-stream_loop",
                "-1",
                "-i",
                gameplay_video,
                "-filter_complex",
                top_filter + bot_filter,
                "-map",
                "[vout]",
                "-map",
                "0:a?",
                "-shortest",
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                output_video,
            ]
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                str(start_sec),
                "-t",
                str(duration),
                "-i",
                input_video,
                "-filter_complex",
                top_filter + bot_filter,
                "-map",
                "[vout]",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                output_video,
            ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_sec),
            "-t",
            str(duration),
            "-i",
            input_video,
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            output_video,
        ]

    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=CREATE_NO_WINDOW,
    )


def build_clip_windows(
    segments: list[dict],
    min_clip_sec: float,
    max_clip_sec: float,
    max_clips: int,
):
    windows = []
    cur_start = None
    cur_end = None
    cur_texts = []

    for seg in segments:
        if len(windows) >= max_clips:
            break

        if cur_start is None:
            cur_start = seg["start"]
            cur_end = seg["end"]
            cur_texts = [seg["text"]]
        else:
            if seg["start"] - cur_end > 3.0 and (cur_end - cur_start) >= min_clip_sec:
                windows.append(
                    {
                        "start": cur_start,
                        "end": min(cur_end, cur_start + max_clip_sec),
                        "text": " ".join(cur_texts).strip(),
                    }
                )
                if len(windows) >= max_clips:
                    break
                cur_start = seg["start"]
                cur_end = seg["end"]
                cur_texts = [seg["text"]]
            else:
                cur_end = seg["end"]
                cur_texts.append(seg["text"])

        if (cur_end - cur_start) >= max_clip_sec:
            windows.append(
                {
                    "start": cur_start,
                    "end": round(cur_start + max_clip_sec, 2),
                    "text": " ".join(cur_texts).strip(),
                }
            )
            cur_start = None
            cur_end = None
            cur_texts = []

    if len(windows) < max_clips and cur_start is not None and cur_end is not None:
        if (cur_end - cur_start) >= min_clip_sec:
            windows.append(
                {
                    "start": cur_start,
                    "end": min(round(cur_end, 2), round(cur_start + max_clip_sec, 2)),
                    "text": " ".join(cur_texts).strip(),
                }
            )

    return windows


def _render_single_clip(
    idx: int,
    win: dict,
    job_id: str,
    source_video_path: str,
    webcam_box: tuple[float, float, float, float],
    vertical_9_16: bool,
    gameplay_video: str | None,
) -> dict:
    clip_name = f"{job_id}_clip_{idx}.mp4"
    clip_path = os.path.join(ALL_CLIPS_DIR, clip_name)
    cut_clip_ffmpeg(
        source_video_path,
        clip_path,
        win["start"],
        win["end"],
        webcam_box=webcam_box,
        vertical_9_16=vertical_9_16,
        gameplay_video=gameplay_video,
    )
    return {
        "index": idx,
        "file": clip_path,
        "url": f"/outputs/all_clips/{clip_name}",
        "start": win["start"],
        "end": win["end"],
        "text": win["text"],
    }


@app.get("/")
def serve_home():
    index_path = os.path.join(UI_DIR, "index.html")
    if not os.path.exists(index_path):
        index_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "status": "Backend ready",
        "endpoints": [
            "/prepare-video",
            "/prepare-local-video",
            "/upload-cookies",
            "/render-clips",
            "/edit-clip",
            "/badge-job/{badge_job_id}",
            "/download-clips",
            "/download-job/{dl_job_id}",
            "/job-status/{job_id}",
            "/logo.png",
        ],
    }


@app.get("/cookies-status")
def cookies_status():
    active_file = _resolve_cookies_file()
    return {
        "has_cookies": bool(active_file),
        "saved_path": os.path.join(USER_DATA_DIR, "cookies.txt"),
    }


@app.post("/upload-cookies")
def upload_cookies(req: SaveCookiesRequest):
    content = (req.cookies_content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="cookies.txt मजकूर रिकामा आहे.")
    target_path = os.path.join(USER_DATA_DIR, "cookies.txt")
    with open(target_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content + "\n")
    return {"status": "saved", "path": target_path}


@app.get("/job-status/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job


@app.get("/badge-job/{badge_job_id}")
def get_badge_job(badge_job_id: str):
    with BADGE_JOBS_LOCK:
        entry = BADGE_JOBS.get(badge_job_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Badge job not found")
        return entry


@app.get("/download-job/{dl_job_id}")
def get_download_job(dl_job_id: str):
    with DOWNLOAD_JOBS_LOCK:
        entry = DOWNLOAD_JOBS.get(dl_job_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Download job not found")
        return entry


@app.post("/prepare-local-video")
def prepare_local_video(req: PrepareLocalRequest):
    cleaned_path = req.file_path.strip().strip('"').strip("'")
    if not cleaned_path or not os.path.exists(cleaned_path):
        raise HTTPException(status_code=404, detail="निवडलेली व्हिडिओ फाइल सापडली नाही.")

    job_id = req.job_id or str(uuid.uuid4())[:8]
    _init_job(job_id, cleaned_path)
    _update_stage_progress(job_id, "download", 100.0, eta_sec=0.0, status="Local file ready", active_stage="transcribe")

    os.makedirs(SOURCES_DIR, exist_ok=True)
    os.makedirs(PREVIEWS_DIR, exist_ok=True)

    try:
        ext = os.path.splitext(cleaned_path)[1] or ".mp4"
        persistent_source = os.path.join(SOURCES_DIR, f"{job_id}_source{ext}")
        with open(cleaned_path, "rb") as src_f, open(persistent_source, "wb") as dst_f:
            while True:
                chunk = src_f.read(1024 * 1024)
                if not chunk:
                    break
                dst_f.write(chunk)

        title = os.path.splitext(os.path.basename(cleaned_path))[0]
        _update_stage_progress(job_id, "download", 100.0, eta_sec=0.0, status="Local file ready", title=title)

        preview_name = f"{job_id}_preview.jpg"
        preview_path = os.path.join(PREVIEWS_DIR, preview_name)
        frame_dims = save_preview_frame(persistent_source, preview_path)

        return _run_transcription_and_prepare_result(
            job_id=job_id,
            title=title,
            persistent_source=persistent_source,
            preview_name=preview_name,
            frame_dims=frame_dims,
            min_clip_sec=req.min_clip_sec,
            max_clip_sec=req.max_clip_sec,
            max_clips=req.max_clips,
        )
    except Exception as e:
        _cleanup_source_video(job_id)
        _update_stage_progress(job_id, "transcribe", 0.0, status="Failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/prepare-video")
def prepare_video(req: PrepareRequest):
    job_id = req.job_id or str(uuid.uuid4())[:8]
    _init_job(job_id, req.url)
    _update_stage_progress(job_id, "download", 1.0, status="Starting download...", active_stage="download")

    os.makedirs(SOURCES_DIR, exist_ok=True)
    os.makedirs(PREVIEWS_DIR, exist_ok=True)

    temp_dir = tempfile.mkdtemp()
    try:
        def _dl_hook(d):
            if d.get("status") == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                pct = (downloaded / total * 100.0) if total > 0 else 0.0
                eta = d.get("eta")
                _update_stage_progress(
                    job_id,
                    "download",
                    pct,
                    eta_sec=float(eta) if eta is not None else None,
                    status=f"Downloading ({pct:.1f}%)",
                    active_stage="download",
                )
            elif d.get("status") == "finished":
                _update_stage_progress(job_id, "download", 98.0, eta_sec=1.0, status="Merging video...")

        cookies_path = _resolve_cookies_file()
        video_template = os.path.join(temp_dir, "source_video.%(ext)s")
        ydl_opts = {
            "format": "best/bestvideo+bestaudio/bv*+ba/b",
            "merge_output_format": "mp4",
            "outtmpl": video_template,
            "noplaylist": True,
            "retries": 10,
            "fragment_retries": 10,
            "concurrent_fragment_downloads": 2,
            "progress_hooks": [_dl_hook],
        }
        if cookies_path:
            ydl_opts["cookiefile"] = cookies_path

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(req.url, download=True)
                title = info.get("title", "untitled_video")
        except Exception as dl_err:
            raise RuntimeError(_format_ytdlp_error(dl_err)) from dl_err

        final_files = [
            os.path.join(temp_dir, f)
            for f in os.listdir(temp_dir)
            if f.startswith("source_video.")
            and not f.endswith((".part", ".ytdl", ".temp"))
            and "." not in f[len("source_video.") :]
        ]
        if not final_files:
            raise RuntimeError("पूर्ण व्हिडिओ फाइल तयार होऊ शकली नाही.")

        downloaded_path = final_files[0]
        ext = os.path.splitext(downloaded_path)[1] or ".mp4"
        persistent_source = os.path.join(SOURCES_DIR, f"{job_id}_source{ext}")
        os.replace(downloaded_path, persistent_source)
        _update_stage_progress(job_id, "download", 100.0, eta_sec=0.0, status="Downloaded", title=title)

        preview_name = f"{job_id}_preview.jpg"
        preview_path = os.path.join(PREVIEWS_DIR, preview_name)
        frame_dims = save_preview_frame(persistent_source, preview_path)

        return _run_transcription_and_prepare_result(
            job_id=job_id,
            title=title,
            persistent_source=persistent_source,
            preview_name=preview_name,
            frame_dims=frame_dims,
            min_clip_sec=req.min_clip_sec,
            max_clip_sec=req.max_clip_sec,
            max_clips=req.max_clips,
        )

    except Exception as e:
        _cleanup_source_video(job_id)
        _update_stage_progress(job_id, "download", 0.0, status="Failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for root, _, files in os.walk(temp_dir, topdown=False):
            for name in files:
                try:
                    os.remove(os.path.join(root, name))
                except OSError:
                    pass
            try:
                os.rmdir(root)
            except OSError:
                pass


@app.post("/render-clips")
def render_clips(req: RenderClipsRequest):
    try:
        webcam_box = validate_webcam_box(
            req.webcam_x, req.webcam_y, req.webcam_w, req.webcam_h
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    source_video_path = _find_source_video(req.job_id)
    if not source_video_path or not os.path.exists(source_video_path):
        raise HTTPException(
            status_code=404,
            detail="या job_id साठी व्हिडिओ सापडला नाही. आधी व्हिडिओ तयार करा.",
        )

    os.makedirs(ALL_CLIPS_DIR, exist_ok=True)
    if req.job_id not in JOBS:
        _init_job(req.job_id)

    try:
        model = _get_whisper_model()
        segments_iter, _ = model.transcribe(source_video_path)
        transcript_segments = [
            {
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": seg.text.strip(),
            }
            for seg in segments_iter
        ]

        clip_windows = build_clip_windows(
            transcript_segments,
            min_clip_sec=req.min_clip_sec,
            max_clip_sec=req.max_clip_sec,
            max_clips=req.max_clips,
        )

        total_clips = len(clip_windows)
        _update_stage_progress(
            req.job_id,
            "clips",
            0.0,
            eta_sec=None,
            status=f"0 / {total_clips} clips",
            done=0,
            total=total_clips,
            active_stage="rendering_clips",
        )

        generated_clips = []
        render_start = time.monotonic()
        done_count = 0

        if clip_windows:
            with ThreadPoolExecutor(max_workers=MAX_CLIP_WORKERS) as executor:
                futures = [
                    executor.submit(
                        _render_single_clip,
                        idx,
                        win,
                        req.job_id,
                        source_video_path,
                        webcam_box,
                        req.vertical_9_16,
                        req.gameplay_video,
                    )
                    for idx, win in enumerate(clip_windows, start=1)
                ]
                for future in as_completed(futures):
                    generated_clips.append(future.result())
                    done_count += 1
                    pct = (done_count / total_clips) * 100.0
                    elapsed = time.monotonic() - render_start
                    avg_per_clip = elapsed / done_count if done_count > 0 else 0.0
                    rem_clips = max(0, total_clips - done_count)
                    eta = avg_per_clip * rem_clips
                    _update_stage_progress(
                        req.job_id,
                        "clips",
                        pct,
                        eta_sec=eta,
                        status=f"{done_count} / {total_clips} clips",
                        done=done_count,
                        total=total_clips,
                        active_stage="rendering_clips",
                    )

            generated_clips.sort(key=lambda item: item["index"])
            for item in generated_clips:
                item.pop("index", None)

        _update_stage_progress(
            req.job_id,
            "clips",
            100.0,
            eta_sec=0.0,
            status=f"{total_clips} / {total_clips} clips done",
            done=total_clips,
            total=total_clips,
            active_stage="completed",
        )

        return {
            "job_id": req.job_id,
            "clips_folder": ALL_CLIPS_DIR,
            "webcam_box": {
                "x": webcam_box[0],
                "y": webcam_box[1],
                "w": webcam_box[2],
                "h": webcam_box[3],
            },
            "clips_count": len(generated_clips),
            "clips": generated_clips,
        }

    except HTTPException:
        raise
    except Exception as e:
        _update_stage_progress(req.job_id, "clips", 0.0, status="Failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_source_video(req.job_id)


def _render_single_edited_clip(src_path: str, safe_name: str, req: EditClipRequest) -> dict:
    speed = max(0.5, min(2.5, float(req.speed)))
    trim_start = max(0.0, float(req.trim_start))

    cmd = ["ffmpeg", "-y", "-ss", str(trim_start)]
    if req.trim_end is not None and float(req.trim_end) > trim_start:
        cmd += ["-t", str(float(req.trim_end) - trim_start)]
    cmd += ["-i", src_path]

    v_filters = [
        "scale=1080:1920:force_original_aspect_ratio=decrease,"
        "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
    ]

    if req.flip_h:
        v_filters.append("hflip")

    br = max(-0.5, min(0.5, float(req.brightness)))
    ct = max(0.5, min(2.0, float(req.contrast)))
    sat = max(0.0, min(3.0, float(req.saturation)))
    if br != 0.0 or ct != 1.0 or sat != 1.0:
        v_filters.append(f"eq=brightness={br:.3f}:contrast={ct:.3f}:saturation={sat:.3f}")

    if abs(speed - 1.0) > 0.01:
        v_filters.append(f"setpts={1.0 / speed:.4f}*PTS")

    temp_files = []
    try:
        cap_txt = re.sub(r"[\r\n]+", " ", req.caption_text.strip()) if req.caption_enabled else ""
        if cap_txt:
            cap_tf = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False)
            cap_tf.write(cap_txt)
            cap_tf.close()
            temp_files.append(cap_tf.name)
            safe_cap_path = cap_tf.name.replace("\\", "/").replace(":", "\\:")

            y_frac = max(0.08, min(0.90, float(req.caption_y_pct)))
            fsize = max(24, min(120, int(req.caption_size)))
            color = re.sub(r"[^a-zA-Z0-9#]", "", req.caption_color) or "yellow"
            v_filters.append(
                f"drawtext=textfile='{safe_cap_path}':fontcolor={color}:fontsize={fsize}:"
                f"borderw=4:bordercolor=black:x=(w-text_w)/2:y=(h*{y_frac:.3f})-(text_h/2)"
            )

        anim_presets = {
            "like_sub_pop": ("LIKE  +  SUBSCRIBE", (255, 0, 51, 240), (255, 255, 255, 255)),
            "sub_bell": ("SUBSCRIBE  |  BELL ON", (24, 24, 24, 235), (255, 214, 10, 255)),
            "like_burst": ("LIKE  -  SHARE  -  SUBSCRIBE", (217, 4, 41, 240), (255, 255, 255, 255)),
        }
        style_key = (req.anim_style or "none").strip().lower()
        has_badge = style_key in anim_presets

        if has_badge:
            badge_text, bg_rgba, fg_rgba = anim_presets[style_key]
            b_font_size = 30 if (req.anim_scale or "small").lower() == "small" else 42
            badge_tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            badge_tf.close()
            temp_files.append(badge_tf.name)
            _create_badge_png(badge_tf.name, badge_text, bg_rgba, fg_rgba, b_font_size)

            cmd += ["-i", badge_tf.name]

            t_start = max(0.0, float(req.anim_start))
            t_end = max(t_start + 0.5, float(req.anim_end))

            pos_key = (req.anim_position or "bottom").strip().lower()
            if pos_key == "top":
                x_expr = "(W-w)/2"
                y_expr = "140"
            elif pos_key == "bottom_left":
                x_expr = "60"
                y_expr = "H-h-180"
            elif pos_key == "bottom_right":
                x_expr = "W-w-60"
                y_expr = "H-h-180"
            else:
                x_expr = "(W-w)/2"
                y_expr = "H-h-180"

            base_chain = ",".join(v_filters)
            filter_complex = (
                f"[0:v]{base_chain}[vbase];"
                f"[vbase][1:v]overlay=x={x_expr}:y={y_expr}:enable='between(t,{t_start:.2f},{t_end:.2f})'[vout]"
            )
            cmd += ["-filter_complex", filter_complex, "-map", "[vout]", "-map", "0:a?"]
        else:
            cmd += ["-vf", ",".join(v_filters)]

        if req.mute:
            cmd += ["-an"]
        else:
            a_filters = []
            vol = max(0.0, min(4.0, float(req.volume)))
            if abs(vol - 1.0) > 0.01:
                a_filters.append(f"volume={vol:.3f}")

            rem_speed = speed
            while rem_speed > 2.0:
                a_filters.append("atempo=2.0")
                rem_speed /= 2.0
            while rem_speed < 0.5:
                a_filters.append("atempo=0.5")
                rem_speed /= 0.5
            if abs(rem_speed - 1.0) > 0.01:
                a_filters.append(f"atempo={rem_speed:.4f}")

            if a_filters:
                cmd += ["-af", ",".join(a_filters)]
            cmd += ["-c:a", "aac", "-b:a", "128k"]

        out_name = f"edited_{uuid.uuid4().hex[:6]}_{safe_name}"
        out_path = os.path.join(ALL_CLIPS_DIR, out_name)

        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or "").strip().splitlines()[-5:]
            err_msg = "\n".join(err_tail) if err_tail else "ffmpeg failed"
            print("FFMPEG EDIT ERROR:\n", proc.stderr)
            raise HTTPException(status_code=500, detail=f"Clip edit failed: {err_msg}")
    finally:
        for tf_path in temp_files:
            try:
                os.remove(tf_path)
            except OSError:
                pass

    return {
        "edited_file": out_path,
        "filename": out_name,
        "url": f"/outputs/all_clips/{out_name}",
    }


@app.post("/edit-clip")
def edit_clip(req: EditClipRequest):
    targets: list[str] = []
    if req.apply_to_all and req.all_clip_filenames:
        for name in req.all_clip_filenames:
            safe = os.path.basename(name)
            if safe and safe not in targets:
                targets.append(safe)
    if not targets:
        safe_primary = os.path.basename(req.clip_filename)
        if safe_primary:
            targets.append(safe_primary)

    if not targets:
        raise HTTPException(status_code=404, detail="निवडलेली क्लिप सापडली नाही.")

    for safe_name in targets:
        src_path = os.path.join(ALL_CLIPS_DIR, safe_name)
        if not os.path.exists(src_path):
            raise HTTPException(status_code=404, detail=f"क्लिप सापडली नाही: {safe_name}")

    total = len(targets)
    badge_job_id = req.badge_job_id or str(uuid.uuid4())[:8]
    _init_badge_job(badge_job_id, total)

    results = []
    start_ts = time.monotonic()
    try:
        for idx, safe_name in enumerate(targets, start=1):
            src_path = os.path.join(ALL_CLIPS_DIR, safe_name)
            rendered = _render_single_edited_clip(src_path, safe_name, req)
            results.append(rendered)

            elapsed = time.monotonic() - start_ts
            avg_sec = elapsed / idx if idx > 0 else 0.0
            eta = avg_sec * max(0, total - idx)
            _update_badge_job(
                badge_job_id,
                done=idx,
                total=total,
                eta_sec=eta,
                status=f"{idx} / {total} clips applied",
                completed=(idx == total),
            )

        first = results[0]
        payload = {
            "badge_job_id": badge_job_id,
            "edited_file": first["edited_file"],
            "filename": first["filename"],
            "url": first["url"],
            "edited_clips": results,
        }
        _update_badge_job(
            badge_job_id,
            done=total,
            total=total,
            eta_sec=0.0,
            status=f"{total} / {total} clips applied",
            completed=True,
            result=payload,
        )
        return payload
    except HTTPException as he:
        _update_badge_job(
            badge_job_id,
            done=len(results),
            total=total,
            status="Failed",
            completed=True,
            error=str(he.detail),
        )
        raise
    except Exception as e:
        _update_badge_job(
            badge_job_id,
            done=len(results),
            total=total,
            status="Failed",
            completed=True,
            error=str(e),
        )
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/download-clips")
def download_clips_to_folder(req: DownloadClipsRequest):
    downloads_dir = os.path.join(os.path.expanduser("~"), "Downloads")
    os.makedirs(downloads_dir, exist_ok=True)

    unique_names = []
    seen = set()
    for raw_name in req.clip_filenames or []:
        safe_name = os.path.basename(raw_name)
        if not safe_name or safe_name in seen:
            continue
        seen.add(safe_name)
        if os.path.exists(os.path.join(ALL_CLIPS_DIR, safe_name)):
            unique_names.append(safe_name)

    if not unique_names:
        raise HTTPException(status_code=404, detail="Downloads मध्ये सेव्ह करण्यासाठी कोणतीही क्लिप सापडली नाही.")

    total = len(unique_names)
    dl_job_id = req.dl_job_id or str(uuid.uuid4())[:8]
    _init_download_job(dl_job_id, total)

    saved_files = []
    start_ts = time.monotonic()
    for idx, safe_name in enumerate(unique_names, start=1):
        src_path = os.path.join(ALL_CLIPS_DIR, safe_name)
        dst_path = os.path.join(downloads_dir, safe_name)
        with open(src_path, "rb") as src_f, open(dst_path, "wb") as dst_f:
            while True:
                chunk = src_f.read(1024 * 1024)
                if not chunk:
                    break
                dst_f.write(chunk)
        saved_files.append(dst_path)

        elapsed = time.monotonic() - start_ts
        avg_sec = elapsed / idx if idx > 0 else 0.0
        eta = avg_sec * max(0, total - idx)
        _update_download_job(
            dl_job_id,
            done=idx,
            total=total,
            eta_sec=eta,
            status=f"{idx} / {total} saved",
            completed=(idx == total),
        )

    _update_download_job(
        dl_job_id,
        done=total,
        total=total,
        eta_sec=0.0,
        status=f"{total} / {total} saved",
        completed=True,
    )

    return {
        "status": "saved",
        "dl_job_id": dl_job_id,
        "downloads_dir": downloads_dir,
        "count": len(saved_files),
        "saved_files": saved_files,
    }
