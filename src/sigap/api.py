from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .config import Settings

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    text: str = Field(min_length=2, max_length=1000)
    staff_id: str = "staff-01"
    outlet_id: str = "kemang"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="SIGAP", version="0.1.0", description="Voice-first operations agent over business data.")
    agent = Agent(settings)
    app.state.agent = agent

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "provider": settings.llm_provider, "chunks": len(agent.kb.chunks)}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        return agent.ask(req.text, staff_id=req.staff_id, outlet_id=req.outlet_id).as_dict()

    @app.post("/ask/audio")
    def ask_audio(
        file: UploadFile = File(...),
        staff_id: str = Form("staff-01"),
        outlet_id: str = Form("kemang"),
    ) -> dict:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file.file.read())
            path = tmp.name
        try:
            result = agent.ask("", staff_id=staff_id, outlet_id=outlet_id, audio_path=path)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        finally:
            Path(path).unlink(missing_ok=True)
        return result.as_dict()

    @app.get("/handoffs")
    def handoffs(status: str = "open") -> dict:
        return {"items": agent.handoffs(status)}

    @app.get("/metrics")
    def metrics() -> dict:
        return agent.tracer.metrics()

    return app


app = create_app()
