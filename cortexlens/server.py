"""Web server: serves the viewer and streams activation events over a websocket."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .adapters import Adapter

VIEWER_DIR = Path(__file__).parent / "viewer"
MAX_TOKENS_CAP = 1024


def create_app(adapter: Adapter) -> FastAPI:
    app = FastAPI(title="cortexlens")
    lock = asyncio.Lock()  # one generation at a time; models are not re-entrant

    @app.get("/api/info")
    def info():
        return adapter.info().to_event()

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        await socket.send_json(adapter.info().to_event())
        loop = asyncio.get_running_loop()
        stop = threading.Event()
        task: asyncio.Task | None = None

        async def run(msg: dict):
            queue: asyncio.Queue = asyncio.Queue()
            max_tokens = max(1, min(int(msg.get("max_new_tokens", 64)), MAX_TOKENS_CAP))
            temperature = float(msg.get("temperature", 0.7))
            prompt = str(msg.get("prompt", ""))[:8000]

            def work():
                try:
                    for step in adapter.generate(prompt, max_tokens, temperature, stop):
                        loop.call_soon_threadsafe(queue.put_nowait, step.to_event())
                except Exception as exc:  # surface model errors in the UI
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            async with lock:
                stop.clear()
                fut = loop.run_in_executor(None, work)
                while (event := await queue.get()) is not None:
                    await socket.send_json(event)
                await fut
                await socket.send_json(adapter.info().to_event())  # loop count may have been discovered
                await socket.send_json({"type": "done"})

        try:
            while True:
                msg = await socket.receive_json()
                if msg.get("type") == "generate":
                    if task and not task.done():
                        stop.set()
                        await task
                    task = asyncio.create_task(run(msg))
                elif msg.get("type") == "stop":
                    stop.set()
        except WebSocketDisconnect:
            stop.set()

    app.mount("/", StaticFiles(directory=VIEWER_DIR, html=True), name="viewer")
    return app
