"""
A small web app for the translation model.

    pip install fastapi uvicorn
    python app.py
    then open http://127.0.0.1:8000

Options:
    python app.py --checkpoint checkpoints/last.pt --port 8080

The model loads once at startup. The page sends text to /api/translate and
shows the result. Each line of input is translated separately, since the
model was trained on single sentences.
"""

import argparse
import os
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from translate import Translator

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MAX_CHARS = 2000  # per request, so one paste can't tie the model up for minutes


class TranslateRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS)
    beam: int = Field(4, ge=1, le=10)
    greedy: bool = False


def create_app(translator: Translator) -> FastAPI:
    app = FastAPI(title="English to Hindi transformer")
    lock = threading.Lock()  # one translation at a time; the model isn't shared-safe

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/info")
    def info():
        cfg = translator.model.cfg
        return {
            "step": translator.step,
            "parameters": translator.model.num_params(),
            "layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "heads": cfg.n_heads,
            "vocab_size": cfg.vocab_size,
            "device": str(translator.device),
        }

    # A plain `def` (not async) so FastAPI runs it in a worker thread and the
    # server stays responsive while the model is busy.
    @app.post("/api/translate")
    def translate(req: TranslateRequest):
        lines = req.text.split("\n")
        if not any(line.strip() for line in lines):
            raise HTTPException(status_code=400, detail="Nothing to translate.")

        with lock:
            translator.beam = req.beam
            translator.greedy = req.greedy
            t0 = time.perf_counter()
            out = [translator.translate(line) if line.strip() else "" for line in lines]
            ms = (time.perf_counter() - t0) * 1000

        return {
            "translation": "\n".join(out),
            "milliseconds": round(ms),
            "decoding": "greedy" if req.greedy else f"beam {req.beam}",
        }

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join("checkpoints", "best.pt"))
    p.add_argument("--spm-model", default=os.path.join("data", "spm.model"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    translator = Translator(args.checkpoint, args.spm_model)
    print(f"loaded {args.checkpoint} (step {translator.step}) on {translator.device}")
    torch.set_grad_enabled(False)
    uvicorn.run(create_app(translator), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
