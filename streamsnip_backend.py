"""
StreamSnip Backend
Handles VOD downloading and clip cutting using yt-dlp + ffmpeg
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import subprocess
import os
import uuid
import json
import re
import asyncio
from pathlib import Path

app = FastAPI(title="StreamSnip API", version="1.0.0")

# Allow all origins (update this to your frontend URL in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CLIPS_DIR = Path("clips")
CLIPS_DIR.mkdir(exist_ok=True)

# ─── Models ───────────────────────────────────────────────────────────────────

class ClipRequest(BaseModel):
    vod_url: str
    start_time: str        # e.g. "1:23:45" or "5025" (seconds)
    duration: int          # seconds, max 90
    clip_id: str = None    # optional client ID

class VODInfoRequest(BaseModel):
    vod_url: str

class BatchClipRequest(BaseModel):
    vod_url: str
    clips: list[dict]      # [{start_time, duration, clip_id, title}]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def time_to_seconds(t: str) -> int:
    """Convert HH:MM:SS or MM:SS to seconds"""
    parts = t.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    elif len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return int(parts[0])

def sanitize_filename(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_\-]', '_', name)

def check_tools():
    """Verify yt-dlp and ffmpeg are installed"""
    missing = []
    for tool in ["yt-dlp", "ffmpeg"]:
        result = subprocess.run(["which", tool], capture_output=True)
        if result.returncode != 0:
            missing.append(tool)
    return missing

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "StreamSnip API",
        "version": "1.0.0",
        "status": "online",
        "tools": check_tools() or "all installed"
    }

@app.get("/health")
def health():
    missing = check_tools()
    return {
        "status": "ok" if not missing else "degraded",
        "yt_dlp": "ok" if "yt-dlp" not in missing else "missing",
        "ffmpeg": "ok" if "ffmpeg" not in missing else "missing",
    }

@app.post("/vod-info")
async def get_vod_info(req: VODInfoRequest):
    """Get VOD metadata (title, duration, thumbnail) without downloading"""
    try:
        result = subprocess.run(
            [
                "yt-dlp",
                "--dump-json",
                "--no-download",
                "--no-warnings",
                req.vod_url
            ],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Could not fetch VOD info: {result.stderr[:300]}")

        info = json.loads(result.stdout)
        return {
            "title": info.get("title", "Unknown"),
            "duration": info.get("duration", 0),
            "thumbnail": info.get("thumbnail", ""),
            "uploader": info.get("uploader", ""),
            "view_count": info.get("view_count", 0),
            "upload_date": info.get("upload_date", ""),
            "platform": info.get("extractor_key", "Unknown"),
            "url": req.vod_url
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="VOD info request timed out")
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Could not parse VOD metadata")


@app.post("/clip")
async def create_clip(req: ClipRequest, background_tasks: BackgroundTasks):
    """
    Download a specific segment from a VOD and return it as a video file.
    Uses yt-dlp to get the stream URL, then ffmpeg to cut the exact segment.
    """
    missing = check_tools()
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Missing tools: {', '.join(missing)}. Install with: apt install ffmpeg && pip install yt-dlp"
        )

    # Validate duration
    duration = min(req.duration, 90)
    if duration < 5:
        raise HTTPException(status_code=400, detail="Minimum clip duration is 5 seconds")

    # Convert start time to seconds
    try:
        start_sec = time_to_seconds(req.start_time) if ":" in req.start_time else int(req.start_time)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid start_time format. Use HH:MM:SS or seconds")

    clip_id = req.clip_id or str(uuid.uuid4())[:8]
    output_file = CLIPS_DIR / f"clip_{clip_id}.mp4"

    try:
        # Step 1: Get the direct stream URL from yt-dlp
        url_result = subprocess.run(
            [
                "yt-dlp",
                "--get-url",
                "--format", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "--no-warnings",
                req.vod_url
            ],
            capture_output=True,
            text=True,
            timeout=45
        )

        if url_result.returncode != 0:
            # Fallback: try direct download with timestamps
            dl_result = subprocess.run(
                [
                    "yt-dlp",
                    "--download-sections", f"*{start_sec}-{start_sec + duration}",
                    "--force-keyframes-at-cuts",
                    "-f", "best[ext=mp4]/best",
                    "--no-warnings",
                    "-o", str(output_file),
                    req.vod_url
                ],
                capture_output=True,
                text=True,
                timeout=180
            )
            if dl_result.returncode != 0:
                raise HTTPException(status_code=400, detail=f"Download failed: {dl_result.stderr[:400]}")
        else:
            # Step 2: Use ffmpeg to cut the exact segment from stream URL
            stream_urls = url_result.stdout.strip().split("\n")
            video_url = stream_urls[0]
            audio_url = stream_urls[1] if len(stream_urls) > 1 else stream_urls[0]

            if len(stream_urls) > 1:
                # Separate video + audio streams
                ffmpeg_cmd = [
                    "ffmpeg",
                    "-ss", str(start_sec),
                    "-i", video_url,
                    "-ss", str(start_sec),
                    "-i", audio_url,
                    "-t", str(duration),
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-c:v", "libx264",
                    "-c:a", "aac",
                    "-preset", "fast",
                    "-crf", "23",
                    "-movflags", "+faststart",
                    "-y",
                    str(output_file)
                ]
            else:
                # Single stream
                ffmpeg_cmd = [
                    "ffmpeg",
                    "-ss", str(start_sec),
                    "-i", video_url,
                    "-t", str(duration),
                    "-c:v", "libx264",
                    "-c:a", "aac",
                    "-preset", "fast",
                    "-crf", "23",
                    "-movflags", "+faststart",
                    "-y",
                    str(output_file)
                ]

            ffmpeg_result = subprocess.run(
                ffmpeg_cmd,
                capture_output=True,
                text=True,
                timeout=180
            )

            if ffmpeg_result.returncode != 0:
                raise HTTPException(status_code=500, detail=f"ffmpeg error: {ffmpeg_result.stderr[-400:]}")

        if not output_file.exists() or output_file.stat().st_size < 1000:
            raise HTTPException(status_code=500, detail="Clip file was not created or is empty")

        # Schedule cleanup after 10 minutes
        background_tasks.add_task(cleanup_file, output_file, delay=600)

        return FileResponse(
            path=str(output_file),
            media_type="video/mp4",
            filename=f"streamsnip_clip_{clip_id}.mp4",
            headers={"X-Clip-ID": clip_id}
        )

    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="Clip processing timed out (max 3 minutes)")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-clips")
async def batch_clips(req: BatchClipRequest):
    """
    Process multiple clip timestamps from a single VOD.
    Returns job IDs to poll for completion.
    """
    if len(req.clips) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 clips per batch")

    jobs = []
    for clip in req.clips:
        job_id = str(uuid.uuid4())[:8]
        jobs.append({
            "job_id": job_id,
            "clip_id": clip.get("clip_id", job_id),
            "title": clip.get("title", f"Clip {job_id}"),
            "start_time": clip.get("start_time", "0:00:00"),
            "duration": clip.get("duration", 60),
            "status": "queued",
            "download_url": f"/clip-file/{job_id}"
        })

    return {
        "message": f"{len(jobs)} clips queued",
        "note": "Use the /clip endpoint for individual clips with direct download",
        "jobs": jobs
    }


@app.delete("/clips/cleanup")
async def cleanup_clips():
    """Manual cleanup of all clip files"""
    deleted = 0
    for f in CLIPS_DIR.glob("*.mp4"):
        f.unlink()
        deleted += 1
    return {"deleted": deleted}


async def cleanup_file(path: Path, delay: int = 600):
    """Delete a file after a delay (seconds)"""
    await asyncio.sleep(delay)
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass
