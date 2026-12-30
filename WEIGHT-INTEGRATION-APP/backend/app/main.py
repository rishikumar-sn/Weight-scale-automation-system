from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime
from math import isfinite
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Literal
from urllib.parse import quote

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .core.config import (
    DATABASE_PATH,
    FRONTEND_DIST,
    PROJECT_ROOT,
    SESSIONS_DIR,
    SettingsStore,
)
from .domain.schemas import CameraFlickerSettings, CameraRotationSettings, ClassificationConfirmation, RoiSettings, ScaleSettings, PacketScannerSettings, ModelSettings, StoneAnalysisSettings, TareCaptureRequest, OpenSessionRequest, CaptureSettings
from .domain.workflow import capture_piece_count, class_labels, group_photo_piece_count, is_group_photo
from .hardware.camera import CameraService
from .hardware.scale import ScaleService
from .hardware.video_compression import playback_frames, playback_webm
from .services.analysis_service import AnalysisService
from .analysis.component_presence import blocks_jewellery_labels
from .analysis.annotations import render_capture_review
from .services.capture_service import CaptureService
from .services.compression_service import ArtifactCompressionService
from .services.report_service import GroupPhotoSummary, ReportService
from .services.session_report import generate_session_report
from .services.los_bridge import LOSBridge, inspection_checks, stage_result, stage_video_result
from .services.packet_scan_service import ACCEPTED_TARE_SCAN_STATUSES
from .storage.repository import CaptureRepository, TarePacketConflict
from .video_call.controller import CallController
from .video_call.remote_audit_agent import RemoteAudit
from .video_call.operation import OperationGuard
from .video_call.routes import local_browser, routes as calling_routes


settings_store = SettingsStore()
repository = CaptureRepository(DATABASE_PATH, SESSIONS_DIR)
camera = CameraService(settings_store.get)
scale = ScaleService(settings_store.get, settings_store.remember_scale_device)
reports = ReportService()
artifact_compression = ArtifactCompressionService(repository)
captures = CaptureService(camera, scale, settings_store, repository, artifact_compression)
analysis = AnalysisService(repository, artifact_compression)
logger = logging.getLogger(__name__)
loan_lock = RLock()
tare_capture_lock = Lock()


def _state(capture_id: str) -> dict[str, Any]:
    state = repository.get(capture_id)
    if not state:
        raise HTTPException(status_code=404, detail="Capture not found")
    return analysis.public_state(state)


def _artifact_urls(state: dict[str, Any]) -> dict[str, Any]:
    capture_id = state["id"]
    session_dir = repository.session_dir(capture_id).resolve()

    def url_for(path_value: Any) -> str | None:
        if not path_value:
            return None
        try:
            relative = Path(str(path_value)).resolve().relative_to(session_dir).as_posix()
        except (ValueError, OSError):
            return None
        return f"/api/captures/{capture_id}/artifacts/{relative}"

    result = state.get("result") or {}
    classification_items = {
        int(item.get("index", 0)): item
        for item in ((state.get("classification") or {}).get("items") or [])
        if int(item.get("index", 0)) > 0
    }
    item_media = []
    for item in result.get("items") or []:
        item_index = int(item.get("index", 0))
        classified_item = classification_items.get(item_index) or {}
        item_media.append({
            "index": item_index,
            "crop": url_for((classified_item.get("paths") or {}).get("working")),
            "dimensions": url_for((item.get("dimensions") or {}).get("image")),
            "beads": url_for((item.get("beads") or {}).get("image")),
            "stones": url_for((item.get("stones") or {}).get("image")),
        })
    return {
        "original": url_for((state.get("paths") or {}).get("original")),
        "evidence": url_for((state.get("paths") or {}).get("evidence")),
        "before_placement": url_for((state.get("paths") or {}).get("before_placement")),
        "video": f"/api/captures/{capture_id}/video" if (state.get("paths") or {}).get("video") else None,
        "mask": url_for((state.get("paths") or {}).get("mask")),
        "dimensions": url_for((result.get("dimensions") or {}).get("image")),
        "beads": url_for((result.get("beads") or {}).get("image")),
        "stones": url_for((result.get("stones") or {}).get("image")),
        "items": item_media,
        "pdf": f"/api/captures/{capture_id}/report.pdf" if state.get("status") == "complete" and not blocks_jewellery_labels(state) else None,
        "result_image": f"/api/captures/{capture_id}/result.png" if state.get("status") == "complete" and not blocks_jewellery_labels(state) else None,
    }


def _public_capture(state: dict[str, Any]) -> dict[str, Any]:
    payload = analysis.public_state(state)
    verified_packet = payload.pop("los_verified_packet", None)
    payload.pop("los_pledge_job_id", None)
    payload.pop("los_tare_job_id", None)
    for stored, public in (
        ("loan_id", "session_ref"),
        ("loan_packet", "packet_number"),
        ("loan_verification", "packet_verification"),
    ):
        if stored in payload:
            payload[public] = payload.pop(stored)
    if verified_packet is not None:
        payload["packet_number"] = verified_packet
    kind = payload.pop("loan_kind", None)
    if kind in ("single", "group"):
        payload["group_photo"] = kind == "group"
        count = capture_piece_count(payload)
        if kind == "group":
            payload["capture_kind"] = "group"
        elif count:
            payload["capture_kind"] = "multiple" if count > 1 else "single"
    elif kind:
        payload["capture_kind"] = kind
    payload.pop("loan_replaces", None)
    payload["media"] = _artifact_urls(payload)
    return payload


def _frontend_entrypoint() -> str | None:
    try:
        index = (FRONTEND_DIST / "index.html").read_text(encoding="utf-8")
    except OSError:
        return None
    entrypoint = re.search(r'<script\b[^>]*\bsrc="(/assets/[^"]+\.js)"', index)
    return entrypoint[1] if entrypoint else None


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.frontend_entrypoint = _frontend_entrypoint()
    repository.start_run()
    artifact_compression.recover_videos()
    try:
        analysis.preload_models(settings_store.get())
        try:
            captures.packet_scanner.preload()
            logger.info("Packet detector and OCR are ready")
        except Exception:
            logger.exception("Packet scanner could not be preloaded; tare capture will retry")
        camera.start()
        scale.start()
        los_bridge.start()
        calling.start()
        yield
    finally:
        await calling.stop()
        # Stop the LOS worker and hardware producers before inference cleanup.
        # Keep cleanup independent so one failure cannot block the other services.
        for name, cleanup in (
            ("LOS bridge", los_bridge.stop),
            ("capture session", captures.close_recording),
            ("camera", camera.stop),
            ("scale", scale.stop),
            ("analysis", analysis.shutdown),
            ("compression", artifact_compression.shutdown),
        ):
            try:
                cleanup()
            except Exception as exc:  # noqa: BLE001
                print(f"Could not cleanly stop {name}: {exc}")


app = FastAPI(title="Jewellery Capture", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True, "camera": camera.status(), "scale": scale.snapshot()}


@app.post("/api/shutdown", status_code=202)
def shutdown_backend(request: Request, background_tasks: BackgroundTasks):
    """Finish this response, then ask Uvicorn to shut down gracefully."""
    callback = getattr(request.app.state, "request_shutdown", None)
    if not callable(callback):
        raise HTTPException(
            status_code=503,
            detail="Graceful shutdown is available when the backend is started with run.py.",
        )
    if getattr(request.app.state, "shutdown_requested", False):
        return {"ok": True, "message": "Backend shutdown is already in progress."}
    with loan_lock:
        if repository.has_pending_analysis():
            raise HTTPException(status_code=409, detail="Wait for the remaining analysis to finish before shutting down.")
        request.app.state.shutdown_requested = True
    background_tasks.add_task(callback)
    return {"ok": True, "message": "Backend is shutting down safely."}


def _mark_local_ui(connection: Request | WebSocket):
    seen = getattr(app.state, "browser_ui_seen", None)
    if seen is not None and connection.client and connection.client.host in {"127.0.0.1", "::1"}:
        seen.set()


@app.get("/api/live")
def live_status(request: Request):
    _mark_local_ui(request)
    return live_state(request)


def live_state(connection=None):
    latest = repository.latest_in_run()
    return {
        "live_calls": calling.configured and bool(connection and local_browser(connection)),
        "run_id": repository.run_id,
        "frontend_entrypoint": getattr(app.state, "frontend_entrypoint", None),
        "los": los_bridge.status(),
        "capture_session": captures.session.status(),
        "camera": camera.status(),
        "scale": scale.snapshot(),
        "latest": _public_capture(latest) if latest else None,
    }


@app.get("/api/video")
def video():
    return StreamingResponse(camera.mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/capture-session", status_code=201)
def start_capture_session(session_ref: int, automatic: bool = False):
    with loan_lock:
        session = _editable_loan(session_ref)
        if automatic:
            return _arm_recording_for_loan(session)
        if _session_detail(session)["pending_capture"]:
            raise HTTPException(status_code=409, detail="Finish or remove the current capture first.")
        if not captures.recording_enabled():
            raise HTTPException(status_code=409, detail="Video recording is disabled.")
        current = captures.session.status()
        if current and current["scope"] == session_ref:
            return current
        captures.close_recording()
        try:
            return captures.session.start(scope=session_ref, job_id=session.get("los_job_id"))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/capture-session/{session_id}", status_code=204)
def cancel_capture_session(session_id: str):
    with loan_lock:
        current = captures.session.status()
        if current and current["id"] == session_id:
            captures.close_recording(current["scope"])


@app.post("/api/camera/reconnect", status_code=202)
def reconnect_camera():
    with loan_lock:
        operation_guard.require_capture()
        captures.close_recording()
        return {"ok": True, "camera": camera.request_reconnect()}


@app.websocket("/ws/live")
async def live_socket(websocket: WebSocket):
    await websocket.accept()
    _mark_local_ui(websocket)
    try:
        while True:
            await websocket.send_json(live_state(websocket))
            await asyncio.sleep(0.4)
    except (WebSocketDisconnect, RuntimeError):
        return


@app.get("/api/settings")
def get_settings():
    return {
        "settings": settings_store.get(),
        "platform": settings_store.platform,
        "labels": class_labels(PROJECT_ROOT / "Classification" / "jewelry_prompts.json"),
    }


@app.put("/api/settings/camera/flicker")
def save_camera_flicker(payload: CameraFlickerSettings):
    with loan_lock:
        operation_guard.require_capture()
        import os
        if payload.mode in {"adaptive", "shutter_100", "shutter_50"} and os.name == "nt":
            raise HTTPException(status_code=422, detail="Exact shutter controls require Linux V4L2. Select a driver or software method on Windows.")
        saved = settings_store.update({"camera": {"anti_flicker_mode": payload.mode}})
        camera.request_reconnect()
        return {"settings": saved}


@app.put("/api/settings/stone-analysis")
def set_stone_analysis(payload: StoneAnalysisSettings):
    return {"settings": settings_store.update({"stone_analysis": payload.model_dump()})}


@app.put("/api/settings/capture")
def set_capture_settings(payload: CaptureSettings):
    with loan_lock:
        return {"settings": captures.apply_recording(payload.record_video)}


@app.put("/api/settings/models")
def set_models(payload: ModelSettings):
    return {"settings": settings_store.update({"models": payload.model_dump()})}


@app.put("/api/settings/scale")
def save_scale(payload: ScaleSettings):
    captures.close_recording()
    try:
        saved = captures.apply_scale(payload.model)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not load scale testbed model: {exc}") from exc
    scale.request_reconnect()
    return {"settings": saved, "scale": scale.snapshot()}


@app.put("/api/settings/packet-scanner")
def save_packet_scanner(payload: PacketScannerSettings):
    try:
        return {"settings": captures.packet_scanner.apply_model(payload.model)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not apply packet model: {exc}") from exc


@app.put("/api/settings/rois")
def save_rois(payload: RoiSettings):
    with loan_lock:
        operation_guard.require_capture()
        previous = settings_store.get()
        saved = settings_store.update({"rois": payload.model_dump()})
        if (saved["camera"].get("anti_flicker_mode") == "adaptive"
                and saved["rois"].get("processing") != previous["rois"].get("processing")):
            camera.request_reconnect()
        return saved


@app.put("/api/settings/camera/rotation")
def save_camera_rotation(payload: CameraRotationSettings):
    with loan_lock:
        operation_guard.require_capture()
        captures.close_recording()
        saved = settings_store.update_camera_rotation(payload.rotation)
        camera.set_rotation(saved["camera"]["rotation"])
        return {"settings": saved}


@app.post("/api/settings/rois/apriltag/refresh")
def refresh_apriltag_roi():
    with loan_lock:
        operation_guard.require_capture()
        try:
            return captures.refresh_apriltag_roi()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _loan(loan_id: int) -> dict[str, Any]:
    loan = repository.get_loan(loan_id)
    if loan is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return loan


def _require_capture_access(session_ref: int | None, session: dict[str, Any] | None = None):
    operation_guard.require_capture()
    if los_bridge.enabled:
        status = los_bridge.status()
        if (
            session_ref is None or status["session_ref"] != session_ref
            or status["phase"] != "capturing" or status["operation"] != "capture_jewellery"
        ):
            raise HTTPException(status_code=409, detail="Wait for an active EMBSYS LOS jewellery assignment.")
    elif session_ref is not None and (session or _loan(session_ref)).get("los_job_id"):
        raise HTTPException(status_code=409, detail="Open this loan through EMBSYS LOS to resume capture.")


def _editable_loan(loan_id: int) -> dict[str, Any]:
    loan = _loan(loan_id)
    _require_capture_access(loan_id, loan)
    if loan["jewellery_completed_at"]:
        raise HTTPException(status_code=409, detail="Jewellery capture is already complete for this session.")
    return loan


def _loan_records(loan_id: int):
    for row in repository.loan_captures(loan_id):
        state = repository.get(row["id"])
        if state is not None:
            yield row, state


def _public_session(session: dict[str, Any]) -> dict[str, Any]:
    fields = session.copy()
    fields.pop("los_job_id", None)
    fields.pop("los_revoked_at", None)
    fields["session_id"] = fields.pop("loan_id")
    return fields


def _session_detail(session: dict[str, Any]) -> dict[str, Any]:
    accepted = {"captures": [], "pledge": [], "release": []}
    pending = None
    processing_count = 0
    individual_count = 0
    confirmed_individual_count = 0
    failed_captures = []
    records = list(_loan_records(session["id"]))
    for row, state in records:
        if row["loan_removed_at"]:
            continue
        kind = row["loan_kind"]
        jewellery = kind in ("single", "group")
        group_photo = is_group_photo(kind, state)
        if jewellery:
            if state["status"] in ("captured", "awaiting_confirmation"):
                pending = _public_capture(state)
            elif state["status"] == "processing":
                processing_count += 1
                if not group_photo:
                    confirmed_individual_count += 1
            elif state.get("piece_count") and state["status"] in ("failed", "rejected"):
                failed_captures.append({
                    "id": state["id"],
                    "captured_at": state["captured_at"],
                    "reason": state.get("rejection_reason") or (state.get("job") or {}).get("error")
                              or "Analysis was interrupted. Replace this capture.",
                })
            if state["status"] != "complete" or blocks_jewellery_labels(state):
                continue
            if not group_photo:
                individual_count += 1
                confirmed_individual_count += 1
        elif not row["loan_packet"]:
            continue
        accepted["captures" if jewellery else kind].append({
            "id": state["id"],
            "captured_at": state["captured_at"],
            "weight_g": state.get("weight_g"),
            "piece_count": (
                group_photo_piece_count(state, session.get("declared_piece_count"))
                if group_photo else capture_piece_count(state) if jewellery else None
            ),
            "packet_number": row["loan_packet"],
            "photo_only": bool(state.get("photo_only")),
            "additional_group": group_photo,
            "jewel_number": individual_count if jewellery and not group_photo else None,
            "label": (state.get("classification") or {}).get("confirmed_label") if jewellery else None,
            "has_warnings": any(item.get("errors") for item in ((state.get("result") or {}).get("items") or [])),
            "pre_placement_check": state.get("pre_placement_check"),
            "live_detections": state.get("live_detections"),
            "media": _artifact_urls(state) if (jewellery and session["jewellery_completed_at"]) or not jewellery else None,
        })
    return {
        **_public_session(session), **accepted, "pending_capture": pending,
        "processing_count": processing_count, "failed_captures": failed_captures,
        "individual_count": individual_count, "confirmed_individual_count": confirmed_individual_count,
        "group_capture_ready": session.get("declared_piece_count") == confirmed_individual_count,
        "video": f"/api/sessions/{session['id']}/video" if any(
            state["status"] != "cancelled" and (state.get("paths") or {}).get("video")
            for _, state in records
        ) else None,
    }


def _current_los_tare_capture(session_ref: int, mode: str, job_id: str) -> dict[str, Any] | None:
    for row in reversed(repository.loan_captures(session_ref)):
        if row["loan_kind"] != mode or row["loan_removed_at"]:
            continue
        state = repository.get(row["id"])
        if state and state.get("los_tare_job_id", state.get("los_pledge_job_id")) == job_id:
            return state
    return None


def _arm_recording_for_loan(session: dict[str, Any]):
    if session["jewellery_completed_at"] or session.get("los_revoked_at") or not captures.recording_enabled():
        return None
    current = captures.session.status()
    if (current and current.get("scope") == session["id"] and current.get("operation") == "capture_jewellery"
            and current.get("job_id") == session.get("los_job_id")):
        return current
    detail = _session_detail(session)
    if detail["pending_capture"]:
        return None
    target = session.get("declared_piece_count")
    if target is not None and detail["confirmed_individual_count"] > target:
        return None
    if session.get("los_job_id") and detail["group_capture_ready"] and sum(
        row["additional_group"] for row in detail["captures"]
    ) >= 20:
        return None
    return captures.arm_for_loan(session["id"], job_id=session.get("los_job_id"))


def _open_los_session(job: dict[str, Any]) -> dict[str, Any]:
    with loan_lock:
        if job["operation"] == "capture_jewellery":
            existing = repository.find_loan(job["loan_id"])
            if existing and existing["loan_id"] == job["loan_id"]:
                previous_job_id = existing["los_job_id"]
                if (previous_job_id and previous_job_id != job["job_id"]
                        and los_bridge.cancellation_confirmed(previous_job_id)):
                    # Older station builds saved the receipt without revoking the local session.
                    repository.revoke_los_jewellery(previous_job_id, _timestamp())
            session = repository.open_los_loan(
                job["loan_id"], _timestamp(), job["declared_piece_count"], job["job_id"],
                los_loan_id=job.get("los_loan_id"),
            )
            _arm_recording_for_loan(session)
            return session
        session = repository.find_loan(job["loan_id"])
        if (
            session is None or session["loan_id"] != job["loan_id"]
            or not session["los_job_id"] or not session["jewellery_completed_at"]
            or session["declared_piece_count"] != job["declared_piece_count"]
        ):
            raise ValueError(f"{job['operation'].title()} tare requires the original completed jewellery session on this machine.")
        los_loan_id = job.get("los_loan_id")
        if los_loan_id and los_loan_id != session["los_loan_id"]:
            repository.set_los_loan_id(session["id"], los_loan_id)
            session["los_loan_id"] = los_loan_id
        capture = _current_los_tare_capture(session["id"], job["operation"], job["job_id"])
        if capture and capture.get("loan_packet"):
            session["confirmed_tare_capture"] = capture
        elif not capture or not capture.get("los_verified_packet"):
            captures.arm_for_loan(session["id"], operation=job["operation"], job_id=job["job_id"])
        return session


def _compressed_capture_video(capture_id: str) -> Path:
    folder = repository.session_dir(capture_id) / "capture"
    webm = folder / "video.webm"
    legacy = folder / "video.avi"
    return webm if webm.is_file() or not legacy.is_file() else legacy


def _loan_video_clips(records):
    """All retained recordings of this loan, including failed/replaced attempts."""
    clips = []
    for _, state in sorted(records, key=lambda pair: (pair[1]["captured_at"], pair[1]["id"])):
        if state["status"] == "cancelled" or not (state.get("paths") or {}).get("video"):
            continue
        capture_id = state["id"]
        final = _compressed_capture_video(capture_id)
        raw = final.with_name("video.raw.avi")
        if final.is_file() or raw.is_file():
            clips.append((capture_id, final, raw))
    return clips


def _queue_loan_video(session_ref: int, records: list):
    clips = _loan_video_clips(records)
    if not clips:
        return None, []
    capture_ids = [capture_id for capture_id, _, _ in clips]
    # A new confirmed tare (or other capture) produces a new immutable version,
    # so an older in-flight LOS upload cannot observe a changed file.
    version = hashlib.sha256(json.dumps([(ident, final.suffix) for ident, final, _ in clips]).encode()).hexdigest()
    output = repository.sessions_dir.parent / "loan-videos" / str(session_ref) / f"{version}.webm"
    if not output.is_file():
        for _, final, raw in clips:
            if not final.is_file() and raw.is_file():
                artifact_compression.schedule_video(raw)
        artifact_compression.schedule_loan_video(output, [final for _, final, _ in clips])
    return output, capture_ids


def _loan_video_job(session, records):
    output, capture_ids = _queue_loan_video(session["id"], records)
    if output is None:
        return None
    return {"session": _public_session(_loan(session["id"])),
            "record_ids": [state["id"] for _, state in records],
            "videos": [{"video": "loan_video", "format": "webm", "scope": "loan"}],
            "video_scope": "loan", "capture_ids": capture_ids}


def _previous_loan_video_url(session, records):
    """Use the last acknowledged merged recording while new evidence compresses."""
    job_ids = {session.get("los_job_id")}
    job_ids.update(state.get("los_tare_job_id", state.get("los_pledge_job_id"))
                   for _, state in records)
    outbox = DATABASE_PATH.parent / "los-outbox"
    receipts = []
    for job_id in filter(None, job_ids):
        try:
            receipt = json.loads((outbox / f".loan-video-accepted-{job_id}.json").read_text())
            receipts.append(receipt)
        except (OSError, ValueError):
            continue
    if not receipts:
        return None
    stage_rank = {"jewellery": 0, "pledge": 1, "release": 2}
    latest = max(receipts, key=lambda receipt: (stage_rank.get(receipt["report_stage"], -1),
                                                len(receipt.get("capture_ids", []))))
    return _los_video_link(latest["job_id"], "loan_video")


def _los_video_link(job_id: str, field: str) -> str:
    return f"{los_bridge.url.rstrip('/')}/reports/station-jobs/{job_id}/videos/{field}"


def _legacy_video_coverage(session: dict, records: list, *, current_job, available) -> list:
    """Collect the delivered video associations across all jobs of this loan."""
    outbox = DATABASE_PATH.parent / "los-outbox"
    receipts = {}
    coverage = []
    individual = group = 0
    for row, state in records:
        kind = row["loan_kind"]
        if row["loan_removed_at"] or state["status"] != "complete":
            continue
        if kind in ("single", "group"):
            job_id = session.get("los_job_id")
            if is_group_photo(kind, state):
                group += 1
                field = f"group_{group}_video"
            else:
                individual += 1
                field = f"item_{individual}_video"
        elif kind in ("pledge", "release") and row["loan_packet"]:
            job_id = state.get("los_tare_job_id", state.get("los_pledge_job_id"))
            field = f"{kind}_photo_video"
        else:
            continue
        if not job_id or not (state.get("paths") or {}).get("video"):
            continue
        if job_id not in receipts:
            pending = outbox / f".video-pending-{job_id}.json"
            accepted = (outbox / f".video-accepted-{job_id}").is_dir()
            delivered = set()
            try:
                if pending.is_file():
                    delivered = set(json.loads(pending.read_text()).get("delivered", []))
            except (OSError, ValueError):
                pass
            if job_id == current_job:
                delivered.update(available or ())
            receipts[job_id] = accepted, delivered
        accepted, delivered = receipts[job_id]
        if accepted or field in delivered:
            coverage.append({"job_id": job_id, "video": field})
    return coverage


def _prepare_los_result(job: dict[str, Any], session: dict[str, Any]) -> Path:
    outbox = DATABASE_PATH.parent / "los-outbox"
    existing = outbox / job["job_id"]
    if existing.is_dir():
        return existing
    if job["operation"] in ("pledge", "release"):
        capture = session["confirmed_tare_capture"]
        packet = capture["result"]["packet"]
        photo = f"{job['operation']}_photo"
        manifest = {
            "confirmed": True,
            "verification_result": packet["status"],
            "verification_message": (capture.get("loan_verification") or "")[:500],
            "weight_g": capture["weight_g"],
            "captured_at": capture["captured_at"],
            "packet_id": capture["loan_packet"],
            "barcode": packet.get("barcode"),
            "printed_packet_number": packet.get("printed_packet_number"),
            "photo": photo,
            "station_pdf": "station_report",
        }
        paths = capture["paths"]
        photos = {photo: Path(paths.get("evidence") or paths["original"])}
        records = list(_loan_records(session["id"]))
        video_job = _loan_video_job(session, records)
        previous_url = _previous_loan_video_url(session, records)
        with artifact_compression.activity():
            pdf = generate_session_report(reports, _public_session(session), records, _timestamp(),
                                          loan_video_url=previous_url)
            return stage_result(outbox, job["job_id"], manifest, photos, pdf.getvalue(), video_job=video_job)
    session_ref = session["id"]
    records = list(_loan_records(session_ref))
    states = {state["id"]: state for _, state in records}
    detail = _session_detail(session)
    manifest = {"synthetic": False, "items": [], "group_photos": [], "station_pdf": "station_report"}
    photos = {}
    video_job = _loan_video_job(session, records)
    with artifact_compression.activity():
        for capture in detail["captures"]:
            state = states[capture["id"]]
            group = capture["additional_group"]
            number = len(manifest["group_photos"]) + 1 if group else capture["jewel_number"]
            field = f"group_{number}" if group else f"item_{number}"
            export = {"captured_at": capture["captured_at"], "photo": field}
            if group:
                export["combined_weight_g"] = capture["weight_g"]
                manifest["group_photos"].append(export)
            else:
                export.update(item_number=number, jewellery_type=capture["label"] or "Unknown type",
                              weight_g=capture["weight_g"])
                manifest["items"].append(export)
            paths = state["paths"]
            photos[field] = Path(paths["original"] if group else (paths.get("evidence") or paths["original"]))
        pdf = generate_session_report(reports, _public_session(session), records, session["jewellery_completed_at"])
        return stage_result(outbox, job["job_id"], manifest, photos, pdf.getvalue(), video_job=video_job)


def _prepare_los_video_update(job_id: str, queued: dict) -> Path | None:
    session = queued["session"]
    original_records = set(queued["record_ids"])
    records = [(row, state) for row, state in _loan_records(session["id"])
               if state["id"] in original_records
               or (row["loan_kind"] in ("pledge", "release") and row["loan_packet"]
                   and not row["loan_removed_at"])]
    report_stage = next((mode for mode in ("release", "pledge")
                         if any(row["loan_kind"] == mode and row["loan_packet"]
                                and not row["loan_removed_at"] for row, _ in records)), "jewellery")
    if queued.get("video_scope") == "loan":
        final, capture_ids = _queue_loan_video(session["id"], records)
        if final is None or not final.is_file():
            return None
        manifest = {
            "job_id": job_id, "video_scope": "loan", "station_pdf": "station_report",
            "report_revision": queued.get("report_revision", 1) + 1,
            "report_stage": report_stage,
            "videos": [{"video": "loan_video", "format": "webm", "scope": "loan",
                        "capture_ids": capture_ids}],
            "report_video_refs": [{"job_id": job_id, "video": "loan_video"}],
        }
        with artifact_compression.activity():
            pdf = generate_session_report(reports, session, records, session["jewellery_completed_at"],
                                          loan_video_url=_los_video_link(job_id, "loan_video"))
            return stage_video_result(DATABASE_PATH.parent / "los-outbox", job_id, manifest,
                                      {"loan_video": final}, pdf.getvalue())
    delivered = set(queued.get("delivered", []))
    videos, entries = {}, []
    # Send ready recordings in bounded batches, even if other clips are still compressing.
    for entry in queued["videos"]:
        if entry["video"] in delivered:
            continue
        final = _compressed_capture_video(entry["capture_id"])
        if final.is_file():
            videos[entry["video"]] = final
            entries.append({**entry, "format": final.suffix.lstrip(".")})
        if len(entries) == 100:
            break
    if not entries:
        return None
    available = delivered | set(videos)
    coverage = _legacy_video_coverage(
        _loan(session["id"]), records, current_job=job_id, available=available,
    )
    manifest = {"job_id": job_id, "videos": entries, "station_pdf": "station_report",
                "report_revision": queued.get("report_revision", 1) + 1,
                "report_stage": report_stage, "report_video_refs": coverage}
    with artifact_compression.activity():
        pdf = generate_session_report(reports, session, records, session["jewellery_completed_at"],
                                      loan_video_url=_previous_loan_video_url(_loan(session["id"]), records))
        return stage_video_result(DATABASE_PATH.parent / "los-outbox", job_id, manifest, videos, pdf.getvalue())


def _cancel_los_capture(job_id: str) -> None:
    with loan_lock:
        cancelled_at = _timestamp()
        current = captures.session.status()
        if current and current.get("scope") is not None:
            owner = repository.get_loan(current["scope"])
            if current.get("job_id") == job_id or (
                current.get("operation") == "capture_jewellery" and owner and owner.get("los_job_id") == job_id
            ):
                captures.close_recording(current["scope"])
        repository.revoke_los_jewellery(job_id, cancelled_at)
        repository.cancel_los_tare(job_id, cancelled_at)


def _capture_busy_for_call():
    return (los_bridge.status()["phase"] in {"connecting", "capturing", "uploading", "cancelling"}
            or captures.session.status() is not None or tare_capture_lock.locked()
            or repository.has_pending_analysis()
            or any(los_bridge.outbox.glob(".cancelled-*"))
            or getattr(app.state, "shutdown_requested", False))


operation_guard = OperationGuard(loan_lock, _capture_busy_for_call, DATABASE_PATH.parent / "call-reservation.json")
los_bridge = LOSBridge(
    DATABASE_PATH.parent / "los-outbox", _open_los_session, _prepare_los_result, _cancel_los_capture,
    sample_checks=lambda: inspection_checks(camera.status(), scale.snapshot()),
    prepare_video_update=_prepare_los_video_update, operation_guard=operation_guard,
)
remote_audit = RemoteAudit(los_bridge.connection, camera, scale, captures.packet_scanner,
                           settings_store, DATABASE_PATH.parent / "remote-audit")
calling = CallController(los_bridge.connection, operation_guard, camera, audit=remote_audit)
app.include_router(calling_routes(calling))


@app.post("/api/sessions")
def open_session(payload: OpenSessionRequest):
    with loan_lock:
        operation_guard.require_capture()
        if los_bridge.enabled:
            raise HTTPException(status_code=409, detail="Start jewellery capture from EMBSYS LOS.")
        session = repository.open_loan(payload.session_id, _timestamp(), payload.declared_piece_count)
        _require_capture_access(session["id"], session)
        _arm_recording_for_loan(session)
        return _session_detail(session)


@app.get("/api/sessions")
def list_sessions(q: str = "", eligible: Literal["pledge", "release"] | None = None,
                  limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                  loan_id: str | None = Query(None, min_length=1, max_length=100)):
    return [_public_session(row) for row in repository.list_loans(q.strip(), eligible, limit, offset, loan_id=loan_id)]


@app.get("/api/sessions/{session_ref}/report.pdf")
def session_report(session_ref: int, request: Request, download: bool = False):
    session = _loan(session_ref)
    records = list(_loan_records(session_ref))
    output, _ = _queue_loan_video(session_ref, records)
    video_url = f"{request.base_url}api/sessions/{session_ref}/video" if output is not None else None
    with artifact_compression.activity():
        content = generate_session_report(reports, _public_session(session), records, _timestamp(),
                                          loan_video_url=video_url)
    disposition = "attachment" if download else "inline"
    return StreamingResponse(content, media_type="application/pdf", headers={
        "Content-Disposition": f'{disposition}; filename="session_{session_ref}.pdf"',
        "Cache-Control": "no-store, max-age=0",
    })


@app.get("/api/sessions/{session_ref}/video", response_class=HTMLResponse)
def loan_video_player(session_ref: int):
    _loan(session_ref)
    output, _ = _queue_loan_video(session_ref, list(_loan_records(session_ref)))
    if output is None:
        raise HTTPException(status_code=404, detail="No video was recorded for this loan.")
    if not output.is_file():
        return HTMLResponse(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="4">'
            '<title>Loan video</title><h1>Loan video is being prepared</h1>'
            '<p>The recording will be available after idle compression. This page refreshes automatically.</p></html>',
            headers={"Cache-Control": "no-store"},
        )
    url = f"/api/sessions/{session_ref}/video"
    version = quote(output.stem, safe="")
    return HTMLResponse(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Loan capture video</title>
<style>body{{font:1rem system-ui;margin:2rem auto;padding:0 1rem;max-width:60rem;background:#f6f5ef;color:#16212d}}
video,img{{display:block;max-width:100%;max-height:75vh;margin:1rem auto}}img[hidden]{{display:none}}</style>
<h1>Loan capture video</h1>
<video controls preload="metadata" src="{url}/media?version={version}"></video>
<a href="{url}/download?version={version}">Download video</a>
<button id="fallback" type="button">Play compatible preview</button>
<img id="preview" hidden alt="Loan video frames">
<script>
document.getElementById("fallback").onclick = () => {{
  const preview = document.getElementById("preview"); preview.hidden = false;
  preview.src = "{url}/frames?version={version}";
}};
</script></html>""", headers={"Cache-Control": "no-store"})


def _ready_loan_video(session_ref: int, version: str | None = None) -> Path:
    _loan(session_ref)
    if version is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", version):
            raise HTTPException(status_code=404, detail="Video not found.")
        output = repository.sessions_dir.parent / "loan-videos" / str(session_ref) / f"{version}.webm"
    else:
        output, _ = _queue_loan_video(session_ref, list(_loan_records(session_ref)))
    if output is None:
        raise HTTPException(status_code=404, detail="No video was recorded for this loan.")
    if not output.is_file():
        raise HTTPException(status_code=409, detail="Loan video compression is pending.")
    return output


@app.get("/api/sessions/{session_ref}/video/media")
def loan_video_media(session_ref: int, version: str | None = None):
    return FileResponse(_ready_loan_video(session_ref, version), media_type="video/webm",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/{session_ref}/video/download")
def loan_video_download(session_ref: int, version: str | None = None):
    return FileResponse(_ready_loan_video(session_ref, version), media_type="video/webm",
                        filename=f"loan_{session_ref}.webm", headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/{session_ref}/video/frames")
def loan_video_frames(session_ref: int, version: str | None = None):
    path = _ready_loan_video(session_ref, version)
    def frames():
        with artifact_compression.activity():
            yield from playback_webm(path)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/{session_ref}")
def get_session(session_ref: int):
    return _session_detail(_loan(session_ref))


@app.post("/api/sessions/{session_ref}/finish")
def finish_session(session_ref: int):
    with loan_lock:
        session = _loan(session_ref)
        detail = _session_detail(session)
        if session["jewellery_completed_at"]:
            return detail
        _require_capture_access(session_ref, session)
        if detail["pending_capture"]:
            raise HTTPException(status_code=409, detail="Finish or remove the current capture first.")
        if detail["processing_count"]:
            raise HTTPException(status_code=409, detail="Wait for the remaining analysis to finish.")
        if detail["failed_captures"]:
            raise HTTPException(status_code=409, detail="Remove the failed captures before finishing.")
        target = session.get("declared_piece_count")
        if target is not None and detail["individual_count"] != target:
            raise HTTPException(status_code=409, detail=f"Save exactly {target} individual jewel photos before finishing.")
        if not detail["individual_count"]:
            raise HTTPException(status_code=409, detail="Save at least one jewellery capture first.")
        if session.get("los_job_id"):
            if not any(capture["additional_group"] for capture in detail["captures"]):
                raise HTTPException(status_code=409, detail="Save a group photo before finishing jewellery.")
            for capture in detail["captures"]:
                weight = capture["weight_g"]
                if weight is None and capture["additional_group"]:
                    continue
                if weight is None or not isfinite(weight) or weight < 0:
                    raise HTTPException(status_code=409, detail="Replace captures with an invalid recorded weight.")
        captures.close_recording(session_ref)
        repository.finish_loan(session_ref, _timestamp())
        _queue_loan_video(session_ref, list(_loan_records(session_ref)))
        if session.get("los_job_id"):
            los_bridge.notify_finished(session["los_job_id"])
        return _session_detail(_loan(session_ref))


@app.delete("/api/sessions/{session_ref}/captures/{capture_id}")
def remove_session_capture(session_ref: int, capture_id: str):
    with loan_lock:
        _editable_loan(session_ref)
        current = captures.session.status()
        if current and current.get("capture_id") == capture_id:
            captures.close_recording(session_ref)
        if not repository.remove_loan_capture(session_ref, capture_id, _timestamp()):
            raise HTTPException(status_code=409, detail="This capture cannot be removed.")
        session = _loan(session_ref)
        _arm_recording_for_loan(session)
        return _session_detail(session)


@app.post("/api/captures")
def create_capture(session_ref: int, reading_id: int | None = None, replaces: str | None = None,
                   recording_session_id: str | None = None, review_id: str | None = None):
    try:
        with loan_lock:
            detail = _session_detail(_editable_loan(session_ref))
            pending = detail["pending_capture"]
            if pending and pending["id"] != replaces:
                raise HTTPException(status_code=409, detail="Finish or recapture the current image first.")
            target = detail["declared_piece_count"]
            if target is not None and detail["confirmed_individual_count"] > target:
                raise HTTPException(status_code=409, detail="Remove the extra individual captures before continuing.")
            kind = "group" if detail["group_capture_ready"] else "single"
            if los_bridge.enabled and kind == "group" and sum(row["additional_group"] for row in detail["captures"]) >= 20:
                raise HTTPException(status_code=409, detail="The LOS accepts at most 20 group photos.")
            options = dict(loan_id=session_ref, loan_kind=kind,
                           replaces=pending["id"] if pending else None, defer_preparation=True)
            current = captures.session.status()
            if recording_session_id:
                if not current or current["scope"] != session_ref or current["id"] != recording_session_id:
                    raise HTTPException(status_code=409, detail="The recording session has changed.")
                captured = captures.capture_in_session(recording_session_id, reading_id, **options)
            elif (captures.recording_enabled() and current and current["scope"] == session_ref
                  and current.get("operation") == "capture_jewellery" and not current["capture_id"]):
                # The assignment already armed recording. The capture button only takes the photo.
                captured = captures.capture_in_session(current["id"], reading_id, **options)
            elif captures.recording_enabled() and (review_id or (pending and current and current["scope"] == session_ref)):
                previous_id = review_id or pending["id"]
                previous = repository.get(previous_id)
                if not previous or previous.get("loan_id") != session_ref:
                    raise HTTPException(status_code=409, detail="This review belongs to another session.")
                captured = captures.recapture_for_review(previous_id, reading_id, **options)
            elif captures.recording_enabled() and los_bridge.enabled:
                # Assignment-time hardware readiness is optional; use the frozen capture
                # frame as a recording fallback without inventing pre-placement evidence.
                captures.close_recording()
                captured = captures.capture_without_baseline(reading_id, **options)
            else:
                captures.close_recording()
                captured = captures.capture(reading_id=reading_id, **options)
            return _public_capture(captured)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _los_tare_assignment(mode: str) -> dict[str, Any]:
    operation_guard.require_capture()
    status = los_bridge.status()
    if not los_bridge.enabled or status["phase"] != "capturing" or status["operation"] != mode:
        raise HTTPException(status_code=409, detail=f"Start {mode} tare from EMBSYS LOS.")
    return status


@app.get("/api/los/{mode}-capture")
def get_los_tare_capture(mode: Literal["pledge", "release"]):
    with loan_lock:
        status = _los_tare_assignment(mode)
        session = _loan(status["session_ref"])
        capture = _current_los_tare_capture(session["id"], mode, status["job_id"])
        return {
            "session": _public_session(session),
            "capture": _public_capture(capture) if capture else None,
            "expected_packet_number": status.get("expected_packet_number"),
        }


@app.post("/api/los/{mode}-capture/{capture_id}/confirm")
def confirm_los_tare_capture(mode: Literal["pledge", "release"], capture_id: str):
    with loan_lock:
        status = _los_tare_assignment(mode)
        capture = _current_los_tare_capture(status["session_ref"], mode, status["job_id"])
        if capture is None or capture["id"] != capture_id:
            raise HTTPException(status_code=409, detail=f"Confirm the latest {mode} capture for this loan.")
        packet = capture["result"]["packet"]
        number = capture.get("los_verified_packet")
        weight = capture["weight_g"]
        expected_packet = status.get("expected_packet_number")
        if mode == "release" and (not expected_packet or number != expected_packet):
            raise HTTPException(status_code=422, detail="Release tare must match the original pledge packet.")
        if (packet["status"] not in ACCEPTED_TARE_SCAN_STATUSES or not isinstance(number, str)
                or not number.strip() or len(number) > 160 or number != packet.get("packet_number")):
            raise HTTPException(status_code=422, detail="Recapture the packet to get a readable packet ID.")
        if weight is None or not isfinite(weight) or weight < 0:
            raise HTTPException(status_code=422, detail="Recapture the packet with a valid weight in grams.")
        capture["loan_packet"] = number
        capture["updated_at"] = _timestamp()
        try:
            repository.save(capture)
        except TarePacketConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if captures.finish_review_recording(capture):
            repository.save(capture)
        _queue_loan_video(status["session_ref"], list(_loan_records(status["session_ref"])))
        los_bridge.notify_finished(status["job_id"])
        return {"confirmed": True}


@app.post("/api/tare-recording-session")
def arm_tare_recording(session_ref: int, mode: Literal["pledge", "release"]):
    with loan_lock:
        if los_bridge.enabled:
            status = _los_tare_assignment(mode)
            if status["session_ref"] != session_ref:
                raise HTTPException(status_code=409, detail="The LOS tare assignment has changed.")
            return captures.arm_for_loan(session_ref, operation=mode, job_id=status["job_id"])
        session = _loan(session_ref)
        _require_capture_access(session_ref, session)
        accepted = {row["loan_kind"] for row in repository.loan_captures(session_ref) if row["loan_packet"]}
        if mode in accepted or (mode == "release" and "pledge" not in accepted):
            return None
        return captures.arm_for_loan(session_ref, operation=mode)


@app.post("/api/tare-captures")
def create_tare_capture(payload: TareCaptureRequest, reading_id: int | None = None):
    try:
        if los_bridge.enabled:
            if not tare_capture_lock.acquire(blocking=False):
                raise HTTPException(status_code=409, detail="Wait for the current packet scan to finish.")
            try:
                def require_assignment():
                    status = _los_tare_assignment(payload.mode)
                    if payload.job_id != status["job_id"] or payload.session_ref != status["session_ref"]:
                        raise HTTPException(status_code=409, detail="The LOS tare assignment has changed.")
                    return status

                def save_tare(state, recording):
                    with loan_lock:
                        require_assignment()
                        captures.attach_tare_review(state, recording, finalize=not state.get("los_verified_packet"))
                        repository.save(state)
                        if not state.get("los_verified_packet"):
                            captures.arm_for_loan(payload.session_ref, operation=payload.mode, job_id=payload.job_id)

                with loan_lock:
                    status = require_assignment()
                    previous = _current_los_tare_capture(payload.session_ref, payload.mode, status["job_id"])
                    if previous and previous.get("loan_packet"):
                        raise HTTPException(status_code=409, detail=f"This {payload.mode} tare is already confirmed.")
                return _public_capture(captures.capture_tare(
                    payload.mode, reading_id=reading_id, loan_id=payload.session_ref,
                    expected_packet=status.get("expected_packet_number"), los_tare_job_id=status["job_id"],
                    check_active=require_assignment, save_capture=save_tare,
                ))
            finally:
                tare_capture_lock.release()
        with loan_lock:
            loan = _loan(payload.session_ref)
            _require_capture_access(payload.session_ref, loan)
            accepted = {
                row["loan_kind"]: row["loan_packet"] for row in repository.loan_captures(loan["id"])
                if row["loan_packet"]
            }
            if payload.mode in accepted:
                raise HTTPException(status_code=409, detail=f"This session already has an accepted {payload.mode} tare.")
            if payload.mode == "release" and "pledge" not in accepted:
                raise HTTPException(status_code=409, detail="Capture a verified pledge tare for this session first.")
            return _public_capture(captures.capture_tare(
                payload.mode, reading_id=reading_id, loan_id=loan["id"],
                expected_packet=accepted.get("pledge") if payload.mode == "release" else None,
            ))
    except TarePacketConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/reports/previous")
def previous_reports(q: str = "", limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    return repository.legacy_reports(q.strip(), limit, offset)


@app.get("/api/captures")
def recent_captures(limit: int = 20):
    rows = repository.list_recent(limit)
    for row in rows:
        state = repository.get(row["id"])
        if state and blocks_jewellery_labels(state):
            row.update(label=None, status="rejected")
    return rows


@app.get("/api/captures/{capture_id}")
def get_capture(capture_id: str):
    return _public_capture(_state(capture_id))


@app.post("/api/captures/{capture_id}/item-type")
def check_item_type(capture_id: str):
    try:
        state = _state(capture_id)
        if state.get("loan_id") is None:
            _require_capture_access(None)
            return _public_capture(analysis.classify(capture_id))
        with loan_lock:
            _editable_loan(state["loan_id"])
            detail = _session_detail(_loan(state["loan_id"]))
            pending = detail["pending_capture"]
            if not pending or pending["id"] != capture_id or pending["status"] != "captured":
                raise HTTPException(status_code=409, detail="This capture is no longer awaiting classification.")
            if state.get("loan_kind") == "group":
                return pending
            captures.prepare_for_analysis(state)
            classified = analysis.classify(capture_id, count_multiple_only=True)
            if classified["status"] == "rejected":
                if captures.finish_review_recording(classified):
                    classified = repository.save(classified)
                _arm_recording_for_loan(_loan(state["loan_id"]))
            return _public_capture(classified)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Capture not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"Item type check failed for {capture_id}: {exc}")
        raise HTTPException(
            status_code=500,
            detail="The item type could not be checked. Please try again.",
        ) from exc


@app.post("/api/captures/{capture_id}/confirm")
def confirm_item_type(capture_id: str, payload: ClassificationConfirmation):
    return _confirm_item_type(capture_id, payload)


@app.post("/api/captures/{capture_id}/corrections")
def save_item_corrections(capture_id: str, payload: ClassificationConfirmation):
    return _confirm_item_type(capture_id, payload, save_only=True)


def _confirm_item_type(
    capture_id: str, payload: ClassificationConfirmation, *, save_only: bool = False,
):
    try:
        with loan_lock:
            if getattr(app.state, "shutdown_requested", False):
                raise HTTPException(status_code=503, detail="The station is shutting down.")
            state = _state(capture_id)
            session_ref = state.get("loan_id")
            if session_ref is None or save_only:
                _require_capture_access(session_ref)
            if session_ref is not None and not save_only:
                session = _editable_loan(session_ref)
                detail = _session_detail(session)
                pending = detail["pending_capture"]
                if not pending or pending["id"] != capture_id:
                    raise HTTPException(status_code=409, detail="This capture is no longer awaiting confirmation.")
                if state.get("loan_kind") == "group":
                    state.update(
                        status="complete", photo_only=True, classification={}, route={}, result={},
                        group_piece_count=session.get("declared_piece_count"),
                        updated_at=_timestamp(),
                        job={"status": "complete", "message": "Group photo saved", "percent": 100},
                    )
                    captures.finish_review_recording(state)
                    state["paths"]["evidence"] = state["paths"]["original"]
                    confirmed_group = repository.save(state)
                    _arm_recording_for_loan(session)
                    return {**_public_capture(confirmed_group), "session": _session_detail(session)}
                if pending["status"] != "awaiting_confirmation":
                    raise HTTPException(status_code=409, detail="Check the jewel type before confirming.")
                if capture_piece_count(state) != 1 or payload.piece_count not in (None, 1):
                    raise HTTPException(status_code=422, detail="Place one jewel on the testbed and retake the photo.")
                target = session.get("declared_piece_count")
                if target is not None and detail["confirmed_individual_count"] >= target:
                    raise HTTPException(status_code=409, detail="The individual jewel count has already been reached.")

            allowed_labels = class_labels(PROJECT_ROOT / "Classification" / "jewelry_prompts.json")
            requested_labels = [item.label for item in (payload.items or [])]
            if payload.label:
                requested_labels.append(payload.label)
            if not requested_labels or any(label not in allowed_labels for label in requested_labels):
                raise HTTPException(status_code=422, detail="Choose an item type from the list.")
            confirmed = _public_capture(analysis.confirm_and_start(
                capture_id,
                payload.label,
                payload.learn,
                [item.model_dump() for item in payload.items] if payload.items else None,
                override_not_gold=payload.override_not_gold,
                save_only=save_only,
                piece_count=payload.piece_count,
                finalize_recording=None if save_only else captures.finish_review_recording,
            ))
            if state.get("loan_id") is not None and not save_only:
                _arm_recording_for_loan(session)
                confirmed["session"] = _session_detail(session)
            return confirmed
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Capture not found") from exc
    except RuntimeError as exc:
        if not save_only:
            with loan_lock:
                rejected = repository.get(capture_id)
                if rejected and rejected["status"] == "rejected":
                    if captures.finish_review_recording(rejected):
                        repository.save(rejected)
                    if rejected.get("loan_id") is not None:
                        _arm_recording_for_loan(_loan(rejected["loan_id"]))
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/captures/{capture_id}/artifacts/{relative_path:path}")
def artifact(capture_id: str, relative_path: str):
    base = repository.session_dir(capture_id).resolve()
    target = (base / relative_path).resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    state = repository.get(capture_id)
    if state and blocks_jewellery_labels(state):
        if target.relative_to(base).parts[0] == 'results':
            raise HTTPException(status_code=409, detail='Analysis is blocked; recapture.')
        evidence = (state.get("paths") or {}).get("evidence")
        if target.name == "classified_evidence.jpg" or (evidence and target == Path(evidence).resolve()):
            # Render old rejected evidence from untouched pixels, without rewriting history.
            import cv2
            from io import BytesIO
            original = cv2.imread(str((state.get("paths") or {}).get("original") or ""))
            if original is None:
                raise HTTPException(status_code=409, detail="Original capture unavailable; recapture.")
            rendered = render_capture_review(original, state, [], rejected=True)
            ok, encoded = cv2.imencode(".jpg", rendered)
            if not ok:
                raise HTTPException(status_code=500, detail="Could not render capture review")
            return StreamingResponse(BytesIO(encoded.tobytes()), media_type="image/jpeg",
                                     headers={"Cache-Control": "no-store"})
    return FileResponse(target)


def _capture_videos(capture_id: str) -> tuple[Path, Path]:
    state = _state(capture_id)
    if not (state.get("paths") or {}).get("video"):
        raise HTTPException(status_code=404, detail="No recording was saved for this capture.")
    folder = repository.session_dir(capture_id) / "capture"
    return _compressed_capture_video(capture_id), folder / "video.raw.avi"


@app.get("/api/captures/{capture_id}/video", response_class=HTMLResponse)
def capture_video_player(capture_id: str):
    final, _ = _capture_videos(capture_id)
    url = f"/api/captures/{quote(capture_id, safe='')}/video"
    native_player = (f'<video controls preload="metadata" src="{url}/media" style="max-width:100%;max-height:75vh"></video>'
                     if final.is_file() and final.suffix == ".webm" else "")
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Capture video</title>
<style>body{{font:1rem system-ui;margin:2rem auto;padding:0 1rem;max-width:60rem;background:#f6f5ef;color:#16212d}}
img{{display:block;max-width:100%;max-height:75vh;margin:1rem auto}}img[hidden]{{display:none}}button,a{{margin-right:1rem}}</style>
<h1>Capture video</h1>
<button id="play" type="button">Play / replay</button>
<button id="stop" type="button">Stop</button>
<a href="{url}/download">Download video</a>
{native_player}
<img id="clip" alt="Recorded camera frames" hidden>
<script>
const clip = document.getElementById("clip");
document.getElementById("play").onclick = () => {{
    clip.hidden = false;
    clip.src = "{url}/frames?" + Date.now();
}};
document.getElementById("stop").onclick = () => {{
    clip.removeAttribute("src");
    clip.hidden = true;
}};
</script></html>""", headers={"Cache-Control": "no-store"})


@app.get("/api/captures/{capture_id}/video/frames")
def capture_video_frames(capture_id: str):
    import cv2

    paths = _capture_videos(capture_id)

    def frames():
        with artifact_compression.activity():
            for path in paths:
                if path.is_file():
                    if path.suffix == ".webm":
                        yield from playback_webm(path)
                        return
                    reader = cv2.VideoCapture(str(path))
                    if reader.isOpened():
                        yield from playback_frames(reader)
                        return
                    reader.release()

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/captures/{capture_id}/video/media")
def capture_video_media(capture_id: str):
    final, _ = _capture_videos(capture_id)
    if final.is_file() and final.suffix == ".webm":
        return FileResponse(final, media_type="video/webm", headers={"Cache-Control": "no-store"})
    raise HTTPException(status_code=404, detail="Browser video is unavailable.")


@app.get("/api/captures/{capture_id}/video/download")
def capture_video_download(capture_id: str):
    final, raw = _capture_videos(capture_id)
    pending = raw.is_file()
    if final.is_file():
        mime = "video/webm" if final.suffix == ".webm" else "video/x-msvideo"
        return FileResponse(final, media_type=mime, filename=f"capture{final.suffix}",
                            headers={"Cache-Control": "no-store"})
    if pending:
        raise HTTPException(status_code=409, detail="Video compression is pending. "
                                                   "Try downloading again after the app has been idle.")
    raise HTTPException(status_code=404, detail="The recording is unavailable.")


def _capture_group_summary(state: dict[str, Any]) -> GroupPhotoSummary | None:
    if not is_group_photo(state.get("loan_kind"), state):
        return None
    if state.get("loan_id") is None:
        return GroupPhotoSummary.from_capture(state, None, [])
    session = _loan(state["loan_id"])
    individuals = [
        capture for row, capture in _loan_records(session["id"])
        if row["loan_kind"] == "single" and not row["loan_removed_at"]
        and capture["status"] == "complete" and not blocks_jewellery_labels(capture)
        and not is_group_photo(row["loan_kind"], capture)
    ]
    return GroupPhotoSummary.from_capture(state, session.get("declared_piece_count"), individuals)


@app.get("/api/captures/{capture_id}/report.pdf")
def report(capture_id: str, request: Request, download: bool = False):
    state = _state(capture_id)
    if blocks_jewellery_labels(state) or state.get("status") != "complete":
        raise HTTPException(status_code=409, detail="Results are not ready")
    if state.get("loan_id") is not None:
        output, _ = _queue_loan_video(state["loan_id"], list(_loan_records(state["loan_id"])))
        video_url = f"/api/sessions/{state['loan_id']}/video" if output is not None else None
    else:
        video_url = _artifact_urls(state)["video"]
    with artifact_compression.activity():
        content = reports.generate(state, group=_capture_group_summary(state),
                                   video_url=str(request.base_url) + video_url.lstrip("/") if video_url else None)
    disposition = "attachment" if download else "inline"
    return StreamingResponse(
        content,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'{disposition}; filename="jewellery_{capture_id}.pdf"',
            "Cache-Control": "no-store, max-age=0",
        },
    )


@app.get("/api/captures/{capture_id}/result.png")
def result_image(capture_id: str, download: bool = False):
    state = _state(capture_id)
    if blocks_jewellery_labels(state) or state.get("status") != "complete":
        raise HTTPException(status_code=409, detail="Results are not ready")
    disposition = "attachment" if download else "inline"
    if state.get("capture_type") == "tare":
        evidence = Path(str((state.get("paths") or {}).get("evidence") or ""))
        if not evidence.is_file():
            raise HTTPException(status_code=404, detail="Tare result image is unavailable")
        return FileResponse(
            evidence,
            media_type="image/png",
            headers={
                "Content-Disposition": f'{disposition}; filename="tare_{capture_id}.png"',
                "Cache-Control": "no-store, max-age=0",
            },
        )
    with artifact_compression.activity():
        content = reports.generate_result_image(state, group=_capture_group_summary(state))
    return StreamingResponse(
        content,
        media_type="image/png",
        headers={
            "Content-Disposition": f'{disposition}; filename="jewellery_{capture_id}.png"',
            "Cache-Control": "no-store, max-age=0",
        },
    )


@app.get("/brand/company")
def company_logo():
    return FileResponse(PROJECT_ROOT / "assets" / "branding" / "embsys_logo.png")


@app.get("/brand/client")
def client_logo():
    return FileResponse(
        PROJECT_ROOT / "assets" / "branding" / "logo.jpg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.get("/{path:path}")
    def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = FRONTEND_DIST / path
        if path and path != "index.html" and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-store"})
