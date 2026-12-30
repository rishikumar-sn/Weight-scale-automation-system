"""Reconcile local call ownership and media against authenticated LOS snapshots."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import socket
from collections import deque
from datetime import datetime
from http.client import HTTPException as TransportError
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

from ..services.los_station import LOSResponseError
from .camera_publisher import CameraPublisher

logger = logging.getLogger(__name__)
MEDIA = {"CONNECTING", "ACTIVE", "RECONNECTING"}
TERMINAL = {"COMPLETED", "DECLINED", "CANCELLED", "MISSED", "FAILED"}
TRANSPORT = (OSError, TransportError, ValueError)
LEASE_SECONDS = 20
MODE = "backend_camera"


def problem(status, code, message):
    return LOSResponseError(status, {"code": code, "message": message})


def seconds_left(snapshot, field):
    if not snapshot.get(field):
        return 0
    return (datetime.fromisoformat(snapshot[field]) - datetime.fromisoformat(snapshot["server_time"])).total_seconds()


class CallController:
    def __init__(self, connection, guard, camera, audit=None):
        self.connection = connection
        self.guard = guard
        self.camera = camera
        self.configured = bool(connection.url and os.getenv("LIVE_CALLS_ENABLED", "").lower() in {"1", "true", "yes"})
        self.sdk_available = bool(importlib.util.find_spec("livekit") and importlib.util.find_spec("livekit.rtc"))
        self.enabled = False
        self.online = False
        self.events_online = False
        self.history_identity = {}
        self.hostname = socket.gethostname()
        self.call = None
        self.outcome = None
        self.closed_calls = deque(maxlen=128)
        self.owner = None
        self.browser_until = 0.0
        self.camera_until = 0.0
        self.camera_task = None
        self.publisher = None
        self.local_ready = False
        self.terminating = False
        self.recovery_until = monotonic() + LEASE_SECONDS if guard.recovered else 0
        self.ring_until = 0.0
        self.heartbeat = 5
        self.lock = asyncio.Lock()
        self.wake = asyncio.Event()
        self.workers = []
        self.reconcile = True
        self.advertised_idle = False
        self.capability_at = 0.0
        self.current_at = 0.0
        self.camera_report_at = 0.0
        self.last_camera_state = None
        self.last_ui_report = 0.0
        self.last_ui_state = None
        self.operation_state = "RECOVERY_REQUIRED" if guard.recovered else "AVAILABLE"
        self.authorized = False
        self.identity_at = 0.0
        self.audit = audit
        self.audit_start = None
        self.audit_sync_pending = False
        if audit:
            audit.lease = self.audit_lease
            audit.context = self.audit_context

    def start(self):
        if self.configured or self.guard.recovered:
            self.workers = [asyncio.create_task(self.run()), asyncio.create_task(self.events())]
            if self.configured and self.audit:
                self.audit_start = asyncio.create_task(self.audit.start())

    async def stop(self):
        for worker in self.workers:
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        if self.audit_start:
            await self.audit_start
            await self.audit.stop()
        await self.stop_camera()

    def audit_context(self):
        call = self.call
        if (not self.audit or not self.audit.ready or not self.audit.server_enabled
                or not call or call.get("remote_audit_version") != 1 or call["status"] not in MEDIA
                or not self.owner or self.terminating):
            return None
        generation = call.get("reservation_generation")
        key = (call["call_id"], generation)
        return key if generation and self.guard.call_key == key else None

    def audit_lease(self):
        call = self.call
        key = self.audit_context()
        if (key and call and key[0] == call["call_id"] and call["status"] == "ACTIVE"
                and self.authorized and self.local_ready
                and self.online and not self.audit_sync_pending
                and monotonic() < min(self.browser_until, self.camera_until)):
            return key
        return None

    def audit_busy(self):
        return self.audit is not None and self.audit.capturing

    def require_audit_owner(self, tab, call_id):
        self.require_call(call_id)
        self.require_owner(tab)
        key = self.audit_lease()
        if key is None:
            raise problem(409, "audit_reservation_unavailable", "Remote auditing is unavailable for this call.")
        return key

    async def audit_messages(self, tab, call_id):
        key = self.require_audit_owner(tab, call_id)
        messages = await self.audit.messages(*key)
        if self.require_audit_owner(tab, call_id) != key:
            raise problem(409, "audit_reservation_unavailable", "Remote auditing is unavailable for this call.")
        return messages

    async def audit_language(self, language):
        if not self.audit or not self.audit.ready:
            raise problem(404, "audit_unavailable", "Remote auditing is disabled on this station.")
        return await self.audit.set_language(language)

    async def request(self, method, suffix="", payload=None):
        return await asyncio.to_thread(self.connection.call_request, method, suffix, payload)

    async def post(self, action, payload):
        return await self.request("POST", f"/{self.call['call_id']}/{action}", payload)

    async def mutate(self, action, request_id=None, reason=None):
        body = {"expected_version": self.call["state_version"], "client_request_id": request_id or str(uuid4())}
        if reason:
            body["reason"] = reason
        async def send():
            try:
                return await self.post(action, body)
            except TRANSPORT:
                return await self.post(action, body)

        try:
            result = await send()
        except LOSResponseError as exc:
            if not isinstance(exc.detail, dict) or exc.detail.get("code") != "stale_version":
                raise
            self.apply(await self.request("GET", f"/{self.call['call_id']}"))
            status = self.call["status"]
            if action == "end" and (status in TERMINAL or status == "ENDING"):
                return self.call
            if status not in (MEDIA if action == "end" else {"RINGING"}):
                raise
            body["expected_version"] = self.call["state_version"]
            result = await send()
        self.apply(result)
        return result

    def apply(self, value):
        if value is None or value["call_id"] in self.closed_calls:
            return
        old = self.call if self.call and self.call["call_id"] == value["call_id"] else None
        if old and (old["state_version"] > value["state_version"]
                    or old["status"] in TERMINAL and value["status"] not in TERMINAL):
            return
        self.call = value
        self.history_identity = {key: value.get(key) for key in ("machine_name", "branch_name", "branch_id")}
        self.ring_until = monotonic() + seconds_left(value, "expires_at")
        self.heartbeat = max(1, min(10, value.get("heartbeat_seconds", self.heartbeat)))
        if value["status"] in TERMINAL:
            self.outcome = value

    async def current(self):
        result = await self.request("GET", "/current")
        self.current_at = monotonic()
        self.reconcile = False
        if result:
            self.apply(result)
        elif self.call or self.guard.call_key is not None:
            self.terminating = True
            await self.stop_camera()
            if monotonic() >= max(self.browser_until, self.recovery_until):
                await self.reset()
        self.online = True
        self.audit_sync_pending = False

    async def reset(self):
        if self.audit_busy():
            return
        await asyncio.to_thread(self.guard.release_call)
        if self.call:
            self.closed_calls.append(self.call["call_id"])
        self.call = None
        self.owner = None
        self.authorized = False
        self.terminating = False
        self.local_ready = False
        self.browser_until = 0.0
        self.recovery_until = 0.0
        self.camera_until = 0.0
        self.last_ui_state = None
        self.last_camera_state = None
        self.advertised_idle = False
        self.capability_at = 0.0

    async def ensure_reservation(self):
        hold = self.call.get("reservation_generation")
        if not hold:
            return False
        key = (self.call["call_id"], hold)
        if self.guard.recovered and self.guard.call_key not in (key, ("pending", None)):
            await asyncio.to_thread(self.guard.release_call)
        return await asyncio.to_thread(self.guard.reserve_call, key)

    async def confirm_local(self):
        if self.local_ready:
            return
        try:
            result = await self.post("local-ready", self.local_body())
        except LOSResponseError as exc:
            if exc.status != 404:
                raise
            # The create response can reach the station just before LOS commits it.
            await asyncio.sleep(0.25)
            result = await self.post("local-ready", self.local_body())
        self.apply(result)
        self.local_ready = True

    def local_body(self):
        return {"reservation_generation": self.call["reservation_generation"], "local_idle": True}

    async def clean(self):
        self.terminating = True
        await self.stop_camera()
        if self.audit_busy():
            return
        if monotonic() < max(self.browser_until, self.recovery_until):
            return
        if not self.call.get("cleanup_required"):
            if not self.call.get("reservation_generation"):
                await self.reset()
            return
        if not self.camera_ready() or not await self.ensure_reservation():
            return
        result = await self.post("cleanup-complete", self.local_body())
        self.apply(result)
        if not result.get("reservation_generation"):
            await self.reset()

    async def stop_camera(self):
        if self.camera_task:
            self.camera_task.cancel()
            await asyncio.gather(self.camera_task, return_exceptions=True)
            self.camera_task = None
            self.publisher = None
            self.last_camera_state = None

    def notify_camera(self):
        self.wake.set()

    async def camera_grant(self, call_id):
        grant = await self.request("POST", f"/{call_id}/media-token", {"participant_role": "station_camera"})
        return self.validate_grant(grant, call_id, "camera")

    def validate_grant(self, grant, call_id, role):
        endpoint = urlsplit(grant["url"])
        if (grant["call_id"] != call_id or grant["participant_identity"] != f"station:{self.connection.station_id}:{role}"
                or endpoint.scheme not in {"wss", "ws"} or not endpoint.hostname
                or endpoint.username or endpoint.password
                or endpoint.scheme == "ws" and endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}):
            raise problem(503, "invalid_media_grant", "LOS returned an invalid or insecure LiveKit grant.")
        return grant

    def start_camera(self, call_id):
        self.publisher = CameraPublisher(self.camera, lambda: self.camera_grant(call_id), self.notify_camera)
        self.camera_task = asyncio.create_task(self.publisher.run())
        self.camera_task.add_done_callback(lambda _: self.notify_camera())
        self.camera_until = monotonic() + LEASE_SECONDS
        self.last_camera_state = None

    def camera_ready(self):
        return self.camera.latest_call_frame(-1) is not None

    async def tick(self):
        now = monotonic()
        camera_ok = self.camera_ready()
        idle = await asyncio.to_thread(self.guard.idle)
        if self.guard.capture_job is not None:
            busy = await asyncio.to_thread(self.guard.capture_busy)
            self.operation_state = "CAPTURE_ACTIVE" if busy else "CAPTURE_RESERVED"
        elif self.terminating and self.guard.call_key:
            self.operation_state = "RECOVERY_REQUIRED"
        elif self.guard.call_key is not None:
            status = self.call["status"] if self.call else None
            self.operation_state = {"ACTIVE": "CALL_ACTIVE", "RECONNECTING": "CALL_RECONNECTING"}.get(status, "CALL_RESERVED")
        else:
            self.operation_state = "AVAILABLE" if idle else "CAPTURE_ACTIVE"

        if self.call and self.call["status"] in MEDIA and self.publisher:
            if now >= min(self.browser_until, self.camera_until) or self.camera_task.done():
                if self.camera_task.done() and not self.camera_task.cancelled() and self.camera_task.exception():
                    logger.warning("Live call camera publication failed (%s).", type(self.camera_task.exception()).__name__)
                self.terminating = True
                await self.stop_camera()

        if self.reconcile or now >= self.current_at + (3 if self.call or not self.events_online else 5):
            await self.current()
        advertise_idle = (self.configured and self.sdk_available and camera_ok
                          and self.call is None and not self.terminating and await asyncio.to_thread(self.guard.idle))
        if now >= self.capability_at + self.heartbeat or self.advertised_idle != advertise_idle:
            capability = {"media_mode": MODE, "local_idle": advertise_idle}
            if self.audit and self.audit.ready and self.audit.server_enabled:
                capability["remote_audit_version"] = 1
            try:
                result = await self.request("POST", "/capabilities", capability)
            except LOSResponseError as exc:
                if exc.status != 422 or "remote_audit_version" not in capability:
                    raise
                capability.pop("remote_audit_version")
                result = await self.request("POST", "/capabilities", capability)
            if self.audit:
                self.audit.config(result)
            advertise_audit = self.audit and self.audit.ready and self.audit.server_enabled
            # Legacy LOS models reject unknown fields. Negotiate before advertising v1.
            self.capability_at = 0 if advertise_audit and "remote_audit_version" not in capability else monotonic()
            self.advertised_idle = advertise_idle
            self.enabled = bool(result["enabled"])
            self.heartbeat = max(1, min(10, result["heartbeat_seconds"]))
        if self.enabled and not self.history_identity and now >= self.identity_at + 60:
            self.identity_at = now
            history = await self.request("GET", "/history?limit=1")
            if history:
                self.history_identity = {key: history[0].get(key) for key in ("machine_name", "branch_name", "branch_id")}
        if not self.call:
            return
        status = self.call["status"]
        if status in TERMINAL or status == "ENDING":
            await self.clean()
            return
        if status == "RINGING":
            if monotonic() >= self.ring_until:
                return
            reserved = await self.ensure_reservation()
            if self.call["outgoing"]:
                if self.owner and reserved and self.enabled and self.configured:
                    await self.confirm_local()
                else:
                    await self.mutate("cancel")
            elif not reserved or not self.enabled or not self.configured or not self.sdk_available or not camera_ok:
                await self.mutate("reject", reason="local_busy" if not reserved else "device_failure")
            return
        if status in MEDIA:
            if self.terminating or not self.owner or not self.enabled or not self.configured:
                self.terminating = True
                await self.stop_camera()
                await self.mutate("end", reason="device_failure")
                return
            if self.publisher:
                report = self.publisher.status()
                if report != self.last_camera_state or now >= self.camera_report_at + self.heartbeat:
                    path = "media-status" if report != self.last_camera_state else "heartbeat"
                    self.apply(await self.post(path, report))
                    self.camera_report_at = monotonic()
                    self.camera_until = self.camera_report_at + LEASE_SECONDS
                    self.last_camera_state = report
            elif not self.authorized and not camera_ok:
                self.terminating = True
                await self.mutate("end", reason="device_failure")

    async def run(self):
        while True:
            try:
                async with self.lock:
                    await self.tick()
            except (LOSResponseError, *TRANSPORT) as exc:
                self.online = isinstance(exc, LOSResponseError) and exc.status not in {401, 403, 404}
                self.audit_sync_pending = True
                self.reconcile = True
            except Exception:
                self.online = False
                self.audit_sync_pending = True
                logger.exception("Live call reconciliation failed.")
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass
            self.wake.clear()

    async def events(self):
        from websockets.asyncio.client import connect
        from websockets.exceptions import WebSocketException

        seen = deque(maxlen=256)
        delay = 1
        while True:
            for url in self.connection.call_urls:
                endpoint = urlsplit(url)
                scheme = "wss" if endpoint.scheme == "https" else "ws"
                try:
                    async with connect(f"{scheme}://{endpoint.netloc}/api/v1/calls/events",
                                       additional_headers=self.connection.auth_headers(), open_timeout=4,
                                       close_timeout=1, max_queue=8, max_size=128 * 1024) as stream:
                        self.events_online = True
                        delay = 1
                        self.reconcile = True
                        self.audit_sync_pending = True
                        self.wake.set()
                        if self.audit:
                            self.audit.wake.set()
                        async for message in stream:
                            event = json.loads(message)
                            event_id = event.get("event_id")
                            if event_id and event_id in seen:
                                continue
                            if event_id:
                                seen.append(event_id)
                            event_type = event.get("type", "")
                            if event_type == "call.weight.updated":
                                continue
                            if event_type.startswith("call.message."):
                                continue
                            if event_type.startswith("audit."):
                                if self.audit and self.call and event.get("call_id") == self.call["call_id"]:
                                    if event_type == "audit.completed":
                                        self.audit.activity = "Audit completed"
                                    if event_type in {"audit.started", "audit.action.requested", "audit.completed"}:
                                        self.audit.wake.set()
                                continue
                            # Use events as invalidation. REST supplies the latest version, including cleanup.
                            self.audit_sync_pending = True
                            self.reconcile = True
                            self.wake.set()
                except (WebSocketException, *TRANSPORT, asyncio.TimeoutError):
                    pass
                finally:
                    self.events_online = False
                    self.audit_sync_pending = True
                    self.trigger_reconcile()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 20)

    def public(self, tab):
        call = self.call if self.call and self.call["status"] not in TERMINAL else None
        if call and self.terminating and call["status"] in MEDIA:
            call = {**call, "local_stopping": True}
        camera = self.publisher.status() if self.publisher else None
        state = {
            "configured": self.configured, "enabled": self.enabled and self.sdk_available,
            "online": self.online, "events_online": self.events_online, "station_id": self.connection.station_id,
            "machine_name": self.history_identity.get("machine_name") or self.hostname,
            "branch": self.history_identity.get("branch_name") or self.connection.branch_code,
            "branch_code": self.history_identity.get("branch_id") or self.connection.branch_code,
            "operation_state": self.operation_state, "callable": self.advertised_idle and not self.call,
            "camera_ready": self.camera_ready(),
            "camera_sharing": bool(camera and camera["video_ready"]),
            "call": call, "outcome": self.outcome, "owner": self.owner == tab,
            "owned_elsewhere": self.owner is not None and self.owner != tab,
            "ring_seconds": max(0, self.ring_until - monotonic()), "heartbeat_seconds": self.heartbeat,
            "error": ("Install the station LiveKit dependencies to enable calling." if not self.sdk_available
                      else "Use an HTTPS LOS address for live calls." if not self.connection.call_urls
                      else None),
        }
        if self.audit and self.audit.ready:
            state["audit_language"] = self.audit.language
            if (self.audit.server_enabled and self.owner == tab and call and call.get("remote_audit_version") == 1
                    and not self.terminating):
                key = (call["call_id"], call.get("reservation_generation"))
                state["audit"] = self.audit.public(key)
                if self.audit_lease() is None:
                    state["audit"]["weight"] = {"connected": False}
                    state["audit"]["network_error"] = call["status"] in {"ACTIVE", "RECONNECTING"}
        return state

    async def start_call(self, tab, target, request_id):
        if not self.enabled or not self.configured or not self.sdk_available or not self.online:
            raise problem(503, "calls_unavailable", "Live calling is unavailable.")
        if (self.call or not self.advertised_idle or not self.camera_ready()
                or not await asyncio.to_thread(self.guard.reserve_call, ("pending", None))):
            raise problem(409, "machine_busy", "The testbed is unavailable for calling.")
        self.owner = tab
        self.outcome = None
        body = {"target_type": target, "client_request_id": request_id}
        try:
            try:
                self.apply(await self.request("POST", payload=body))
            except TRANSPORT:
                self.apply(await self.request("POST", payload=body))
        except LOSResponseError:
            # A retry can race another valid call. Reconcile before releasing the provisional hold.
            self.reconcile = True
            raise
        if not await self.ensure_reservation():
            raise problem(409, "machine_busy", "The testbed could not reserve this call.")
        await self.confirm_local()
        return self.public(tab)

    def require_call(self, call_id):
        if self.call is None or self.call["call_id"] != call_id:
            raise problem(404, "call_not_found", "This call is no longer current.")

    def require_owner(self, tab):
        if self.owner != tab:
            raise problem(409, "other_tab", "This call belongs to another station tab.")

    async def action(self, tab, call_id, action, request_id, reason):
        self.require_call(call_id)
        if action == "accept":
            if self.owner and self.owner != tab:
                self.require_owner(tab)
            if not self.call["can_answer"] or monotonic() >= self.ring_until:
                raise problem(410, "call_expired", "The call is no longer ringing.")
            if (not self.configured or not self.enabled or not self.sdk_available or not self.camera_ready()
                    or not await self.ensure_reservation()):
                raise problem(409, "machine_busy", "The testbed is unavailable for calling.")
            self.owner = tab
            self.outcome = None
            await self.confirm_local()
        elif action == "end":
            self.require_owner(tab)
            self.terminating = True
            await self.stop_camera()
        elif action == "cancel":
            self.require_owner(tab)
        await self.mutate(action, request_id, reason)
        if self.call["status"] in TERMINAL or self.call["status"] == "ENDING":
            await self.stop_camera()
        return self.public(tab)

    async def ui_token(self, tab, call_id):
        self.require_call(call_id)
        self.require_owner(tab)
        if (not self.local_ready or self.terminating or self.call["status"] not in MEDIA
                or not self.configured or not self.enabled):
            raise problem(409, "media_not_accepted", "Media authorization is unavailable.")
        if self.authorized:
            raise problem(409, "media_already_granted", "This tab already has a media session.")
        grant = await self.post("media-token", {"participant_role": "station_ui"})
        self.validate_grant(grant, call_id, "ui")
        self.authorized = True
        self.browser_until = monotonic() + LEASE_SECONDS
        self.start_camera(call_id)
        return {**grant, "lease_seconds": LEASE_SECONDS}

    async def ui_status(self, tab, call_id, report):
        self.require_call(call_id)
        self.require_owner(tab)
        if not self.authorized or self.terminating or self.call["status"] not in MEDIA:
            raise problem(409, "media_ended", "The media session has ended.")
        if monotonic() >= self.browser_until:
            self.terminating = True
            raise problem(410, "media_timeout", "The station media lease expired.")
        changed = report != self.last_ui_state
        if changed or monotonic() >= self.last_ui_report + self.heartbeat - 0.5:
            self.apply(await self.post("media-status" if changed else "heartbeat", {
                **report, "participant_role": "station_ui", "video_ready": False,
            }))
            self.last_ui_report = monotonic()
            self.browser_until = self.last_ui_report + LEASE_SECONDS
            self.last_ui_state = report
        return {"lease_seconds": max(0, self.browser_until - monotonic())}

    async def detached(self, tab, call_id):
        self.require_call(call_id)
        self.require_owner(tab)
        self.browser_until = 0
        self.terminating = True
        await self.stop_camera()
        return {"ok": True}

    def trigger_reconcile(self):
        self.reconcile = True
        self.wake.set()
