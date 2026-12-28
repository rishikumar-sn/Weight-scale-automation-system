"""Loopback-only calling routes for the physical station browser."""
from __future__ import annotations

import asyncio
from http.client import HTTPException as TransportError
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..services.los_station import LOSResponseError
from .remote_audit import LeaseUnavailable

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def local_browser(connection, *, origin_required=False):
    origin = connection.headers.get("origin")
    host = connection.headers.get("host", "")
    # Station startup binds to loopback. Check Host and Origin as well as the
    # connection peer to prevent a remote site invoking the local calling API.
    if not connection.client or connection.client.host not in LOOPBACK:
        return False
    try:
        authority = urlsplit(f"//{host}")
        if authority.hostname not in LOOPBACK or authority.username or authority.path:
            return False
        if origin is None:
            return not origin_required and connection.headers.get("sec-fetch-site") in (None, "same-origin")
        endpoint = urlsplit(origin)
        return endpoint.scheme in {"http", "https"} and endpoint.netloc == host
    except ValueError:
        return False


class Create(BaseModel):
    target_type: Literal["branch_admin", "super_admin"]
    client_request_id: UUID


class Action(BaseModel):
    client_request_id: UUID
    reason: Literal["user_ended", "user_cancelled", "declined", "device_failure"] | None = None


class AudioStatus(BaseModel):
    connection_state: Literal["connecting", "connected", "reconnecting", "disconnected", "failed"]
    audio_ready: bool
    audio_track_sid: str | None = Field(None, max_length=80)


class MessageState(BaseModel):
    status: Literal["DELIVERED", "ACKNOWLEDGED"]


class AuditLanguage(BaseModel):
    language: Literal["en", "ta", "hi"]


def routes(controller):
    router = APIRouter()

    def authorize(request, tab_required=True):
        if not local_browser(request):
            raise HTTPException(403, "Open live calling in the browser running on this station.")
        if not controller.configured:
            raise HTTPException(404, "Live calling is disabled on this station.")
        if tab_required:
            try:
                return str(UUID(request.headers.get("x-call-tab", "")))
            except ValueError:
                raise HTTPException(403, "Invalid station browser session.") from None

    async def execute(function, *args):
        try:
            async with controller.lock:
                value = await function(*args)
            return JSONResponse(value, headers={"Cache-Control": "no-store"})
        except LOSResponseError as exc:
            detail = exc.detail if isinstance(exc.detail, dict) else {
                "code": "los_request_failed", "message": f"LOS could not complete this action (HTTP {exc.status}).",
            }
            raise HTTPException(exc.status, detail) from None
        except (OSError, TransportError, ValueError):
            raise HTTPException(503, {"code": "los_unreachable", "message": "Could not reach LOS. Try again shortly."}) from None
        finally:
            controller.trigger_reconcile()

    @router.websocket("/ws/calls")
    async def events(socket: WebSocket):
        if not controller.configured or not local_browser(socket, origin_required=True):
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            tab = str(UUID(await asyncio.wait_for(socket.receive_text(), 4)))
            while True:
                await socket.send_json(controller.public(tab))
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, ValueError, RuntimeError, asyncio.TimeoutError):
            return

    @router.get("/api/calls/availability")
    async def availability(request: Request):
        return JSONResponse({"configured": controller.configured and local_browser(request)},
                            headers={"Cache-Control": "no-store"})

    @router.get("/api/calls/status")
    async def status(request: Request):
        tab = authorize(request)
        return JSONResponse(controller.public(tab), headers={"Cache-Control": "no-store"})

    @router.get("/api/calls/recipients")
    async def recipients(request: Request):
        authorize(request)
        return await execute(controller.request, "GET", "/recipients")

    @router.get("/api/calls/history")
    async def history(request: Request, offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)):
        authorize(request)
        return await execute(controller.request, "GET", f"/history?offset={offset}&limit={limit}")

    @router.post("/api/calls")
    async def start(request: Request, payload: Create):
        return await execute(controller.start_call, authorize(request), payload.target_type, str(payload.client_request_id))

    @router.post("/api/calls/{call_id}/media-token")
    async def token(request: Request, call_id: UUID):
        return await execute(controller.ui_token, authorize(request), str(call_id))

    @router.post("/api/calls/{call_id}/media-status")
    async def media_status(request: Request, call_id: UUID, payload: AudioStatus):
        return await execute(controller.ui_status, authorize(request), str(call_id), payload.model_dump())

    @router.post("/api/calls/{call_id}/detached")
    async def detached(request: Request, call_id: UUID):
        return await execute(controller.detached, authorize(request), str(call_id))

    @router.post("/api/calls/audit-language")
    async def audit_language(request: Request, payload: AuditLanguage):
        authorize(request)
        return await execute(controller.audit_language, payload.language)

    @router.post("/api/calls/{call_id}/messages/{message_id}/ack")
    async def audit_message(request: Request, call_id: UUID, message_id: UUID, payload: MessageState):
        tab = authorize(request)
        # A slow LOS message acknowledgement must not hold the media lock.
        try:
            state = await controller.audit_message_state(tab, str(call_id), str(message_id), payload.status)
            return JSONResponse(state, headers={"Cache-Control": "no-store"})
        except LOSResponseError as exc:
            detail = exc.detail if isinstance(exc.detail, dict) else {"message": "LOS rejected the acknowledgement."}
            raise HTTPException(exc.status, detail) from None
        except LeaseUnavailable:
            raise HTTPException(409, "The audit call reservation is unavailable.") from None
        except (OSError, TransportError, ValueError):
            raise HTTPException(503, "Could not reach LOS. Try again shortly.") from None

    @router.post("/api/calls/{call_id}/{action}")
    async def mutate(request: Request, call_id: UUID, action: Literal["accept", "reject", "cancel", "end"], payload: Action):
        return await execute(controller.action, authorize(request), str(call_id), action,
                             str(payload.client_request_id), payload.reason)

    return router
