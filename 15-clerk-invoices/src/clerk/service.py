"""The web service: drop PDFs, get the checked table back, download it as a spreadsheet or import file.

Stateless: files are read in memory and nothing is stored, so it runs on a free tier with no disk. Set
CLERK_API_KEY to require an X-API-Key header (do this before putting it on the internet with client documents).
"""

from __future__ import annotations

import hmac
import os
from importlib.resources import files as pkg_files
from typing import Annotated

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from . import export, llm
from .pipeline import process

MAX_FILES = int(os.environ.get("CLERK_MAX_FILES", "100"))
MAX_FILE_MB = float(os.environ.get("CLERK_MAX_FILE_MB", "10"))
COUNTS = {"documents": 0, "review": 0, "batches": 0}

app = FastAPI(title="Clerk", version="1.0")


def _auth(key: str | None) -> None:
    want = os.environ.get("CLERK_API_KEY")
    if want and not (key and hmac.compare_digest(key, want)):
        raise HTTPException(401, "missing or wrong X-API-Key")


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return (pkg_files("clerk") / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/healthz")
def health() -> dict:
    return {"ok": True, "ai_reader": llm.enabled(), "api_key_required": bool(os.environ.get("CLERK_API_KEY"))}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return "".join(f"clerk_{k}_total {v}\n" for k, v in COUNTS.items())


@app.post("/api/extract")
async def extract(
    files: Annotated[list[UploadFile], File()],
    format: Annotated[str, Query(pattern="^(json|xlsx|csv|lines_csv|xero|quickbooks)$")] = "json",
    x_api_key: Annotated[str | None, Header()] = None,
):
    _auth(x_api_key)
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"at most {MAX_FILES} files per batch")
    batch = []
    for f in files:
        data = await f.read(int(MAX_FILE_MB * 1024 * 1024) + 1)
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise HTTPException(413, f"{f.filename}: larger than {MAX_FILE_MB:g} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, f"{f.filename}: not a PDF")
        batch.append(((f.filename or "document.pdf")[:200], data))
    results = process(batch)
    COUNTS["batches"] += 1
    COUNTS["documents"] += len(results)
    COUNTS["review"] += sum(r.status == "review" for r in results)
    if format == "json":
        return JSONResponse(
            {
                "documents": [r.to_dict() for r in results],
                "summary": {
                    "documents": len(results),
                    "ok": sum(r.status == "ok" for r in results),
                    "review": sum(r.status == "review" for r in results),
                },
                "reasons": export.REASONS,
            }
        )
    name, mime = export.FORMATS[format]
    return Response(
        export.render(format, results),
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


def main(port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", port)))
