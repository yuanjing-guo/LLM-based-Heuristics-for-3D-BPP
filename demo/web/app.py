"""Single-user local FastAPI demo. Run with one worker on 127.0.0.1."""

import asyncio
import logging
from collections import deque
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from demo.runner import DemoSession

STATIC = Path(__file__).resolve().parent / "static"
LOGGER = logging.getLogger(__name__)


def create_app(video_dir="video_demo"):
    app = FastAPI(title="Palletization demo")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    session = DemoSession(video_dir=video_dir)
    # TaskConfig and the live revision belong to one local session.
    lock = Lock()
    events = deque(maxlen=64)
    event_lock = Lock()

    def log(message):
        with event_lock:
            event_id = events[-1][0] + 1 if events else 1
            events.append((event_id, message))

    @app.middleware("http")
    async def local_posts(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Cross-origin changes are disabled."}, status_code=403)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/caps")
    def capabilities():
        with lock:
            return session.capabilities()

    @app.post("/api/caps/{key}/{mode}")
    def configure(key: str, mode: str):
        with lock:
            try:
                session.set_capability(key, mode)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            caps = session.capabilities()
            log(f"Selected {caps['policy']} · {caps['physics']} · {caps['buffer_size']} visible")
            return {"ok": True, **caps}

    @app.post("/api/reset")
    def reset():
        with lock:
            session.reset()
            log("Policy and feedback cleared.")
            return {"ok": True, **session.capabilities()}

    @app.post("/api/gen")
    def generate(feedback: str = Form(..., min_length=1, max_length=4000)):
        with lock:
            try:
                status = session.revise(feedback)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            log(f"Revision {status}.")
            return {"ok": True, "status": status}

    @app.post("/api/eval")
    def evaluate(seed: int = Query(0, ge=0), max_steps: int = Query(200, gt=0), video: bool = True):
        with lock:
            caps = session.capabilities()
            log(f"Running {caps['policy']} · seed {seed} · limit {max_steps}")
            try:
                result = session.evaluate(seed=seed, max_steps=max_steps, video=video)
            except Exception as exc:
                LOGGER.exception("Episode failed")
                log("Episode failed. Check the server log.")
                raise HTTPException(500, "Episode failed. Check the server log.") from exc
            row = asdict(result)
            row["protocol"] = caps["protocol"]
            row["video"] = Path(result.video).name if result.video else None
            status = "scored" if result.scored else "unscored"
            log(f"{result.actual_policy} · {result.term} · {status} · {result.util:.2%} occupied")
            return {"ok": not result.error, "scored": result.scored, "settings": caps, **row}

    @app.get("/api/logs")
    async def stream_logs(request: Request):
        # A separate cursor lets multiple tabs see the same bounded history.
        async def stream():
            last = request.headers.get("last-event-id", "")
            cursor = int(last) if last.isdecimal() else 0
            yield ": connected\n\n"
            while not await request.is_disconnected():
                with event_lock:
                    if events and cursor > events[-1][0]:
                        cursor = 0
                    batch = [event for event in events if event[0] > cursor]
                for cursor, message in batch:
                    yield f"id: {cursor}\ndata: {message}\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/api/videos")
    def videos():
        with lock:
            clips = [
                p for p in session.video_dir.glob("*.mp4") if p.is_file() and not p.is_symlink()
            ]
            clips.sort(key=lambda f: (f.stat().st_mtime_ns, f.name), reverse=True)
            return {"videos": [p.name for p in clips]}

    @app.get("/video_demo/{filename}")
    def video_file(filename: str):
        path = session.video_dir / filename
        if (
            path.name != filename
            or path.suffix != ".mp4"
            or path.is_symlink()
            or not path.is_file()
        ):
            raise HTTPException(404, "Recording not found.")
        return FileResponse(path, media_type="video/mp4")

    return app


app = create_app()
