"""An optional page at / that lets a visitor try the gateway in a browser."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

_PAGE = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")


@router.api_route("/", methods=["GET", "HEAD"])
async def demo_page() -> HTMLResponse:
    return HTMLResponse(_PAGE)
