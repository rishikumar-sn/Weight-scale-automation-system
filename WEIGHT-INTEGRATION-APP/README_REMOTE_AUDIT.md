# Live remote auditing

The station uses the existing EMBSYS LOS call and LiveKit room. An accepted auditor can see fresh scale readings, send instructions, and request an original-resolution image, a packet scan, a weight verification image, a jewellery image, or scale status while the station owns the active call reservation. Packet lookup, loan decisions, weight tolerances, evidence access, and audit reports belong to LOS.

## Deploy

1. Deploy [LOS remote audit revision 1846031](https://github.com/rishikumar-sn/Weight-scale-LOS/commit/18460318c2b31da01f4426fd235a85b79da86ea8) or a compatible later revision. Deploy the LOS frontend and backend together, apply PostgreSQL migration `0015` on a UTF-8 database, and enable `LIVE_CALLS_ENABLED=1` and `REMOTE_AUDIT_ENABLED=1` in LOS. Use the [LOS deployment guide](https://github.com/rishikumar-sn/Weight-scale-LOS/blob/18460318c2b31da01f4426fd235a85b79da86ea8/docs/remote-audit-deployment.md).
2. Pair the station using its existing enrollment. See [station setup](README_STATION.md) and [live calling setup](README_LIVE_CALLING.md) for Ubuntu and Windows. Use the enrolled HTTPS LOS address, enable `LIVE_CALLS_ENABLED=1` on the station, and synchronize both system clocks.
3. Start the updated Ubuntu bundle with `bash app.sh start`. On Windows, use `.\scripts\start_windows_offline.ps1` for the offline bundle or the PowerShell instructions in [live calling setup](README_LIVE_CALLING.md) for a source installation. The bundle includes the rebuilt frontend. Source deployments can refresh it with `npm ci --prefix frontend` and `npm run build --prefix frontend`.
4. On LOS, configure each applicable verification tolerance by weight target and native scale precision. Configure sample-based stability only after validating it for that scale. On the station, set **Instruction language** in **Live Video Calling → Audio settings**.

### Station configuration

| Station setting | Default | Behavior |
| --- | --- | --- |
| `LIVE_CALLS_ENABLED` | Off | Enables the existing station calling integration. |
| `REMOTE_AUDIT_ENABLED` | On | Enables station audit support when LOS also enables it and negotiates API version 1. |
| `REMOTE_AUDIT_CAPTURE_WINDOW_SECONDS` | 3 | Maximum interval between the LOS-selected scale reading and its camera image. Use the same setting on both sides. |
| `REMOTE_AUDIT_STORAGE_MIB` | 256 | Maximum combined retained image bytes in the audit journal. Accepted range is 12–2048 MiB. |
| `REMOTE_AUDIT_RETENTION_DAYS` | 7 | Retain unconfirmed or rejected evidence until this many days after command expiry. Accepted range is 1–90 days. |
| `remote_audit.language` in station settings | `en` | Operator preference for the bundled English, Tamil, and Hindi instructions. |

LOS sets the polling rate target with `REMOTE_AUDIT_WEIGHT_HZ`, initially 5 Hz. Readings are sent as they arrive from the device. Some button-driven scales produce fewer samples. The station uses one telemetry request at a time and sends the latest reading after a slow response. Configure inference and devices through the existing station settings.

Audit material is stored in `data/remote-audit/outbox.sqlite3`. On Ubuntu the directory and file are owner-only. On Windows place the station under the intended operator account with private filesystem permissions. The journal records command claims, local evidence IDs, SHA-256 hashes and timestamps before upload. Protect backups of the journal. A successful upload removes the local image bytes. The retention policy applies to remaining images, including those kept after LOS rejects or cancels an action. Evidence over the configured budget is refused before capture.

### API and recovery

The [LOS v1 contract](https://github.com/rishikumar-sn/Weight-scale-LOS/blob/18460318c2b31da01f4426fd235a85b79da86ea8/docs/remote-audit-api.md) defines the wire format. The station reuses the existing backend-only enrollment credentials and `/api/v1/calls/events` socket. Events wake REST reconciliation. The loopback operator UI receives sanitized call status on `/ws/calls`. The read-only Quick Chat inbox polls the tab-owned `GET /api/calls/{call_id}/messages` endpoint for the current call reservation.

- The station sends `remote_audit_version: 1` in the capability heartbeat after LOS advertises audit support and the local journal is ready. Older LOS builds continue to support ordinary calling.
- Telemetry includes the generation, UUID of the native sample, capture time, availability, decimal grams, precision, mode, and hardware stability when available. The station sends an invalidation when the scale loses valid data. The LOS cache enforces the freshness window.
- The executor recovers commands from `pending-actions`, validates the assigned station and active call generation, and runs one hardware operation at a time. It uses the shared original camera frame and configured packet model. The station saves native packet identifiers plus local scanner diagnostics. LOS derives recognition status and resolves packet identifiers to loans.
- The result endpoint takes multipart JSON metadata and an original-resolution JPEG for image actions. `CHECK_SCALE_STATUS` sends metadata only and LOS returns the current telemetry state. For `CAPTURE_WEIGHT`, LOS chooses a fresh stable reading before issuing the command. The station echoes that reading ID and verifies that the scale and camera still agree within the permitted time window.
- Failed uploads retry with bounded backoff using the same action and bytes. If LOS accepted an upload and its response was lost, the retry can confirm the already-recorded result without a second capture. If LOS ends the call or the action expires before confirmation, the station retains the evidence locally according to its retention policy. This LOS revision requires an active call and an unexpired action for result uploads.
- The station can localize the 34 built-in LOS templates from their known text. Custom or edited templates show the exact translation sent by LOS. Free-text messages are displayed as sent.
- LOS v1 accepts `INDIVIDUAL`, `COMBINED`, `EMPTY_PACKET` and `SEALED_PACKET` verification targets. Sealed-packet comparison needs a reference that the current LOS loan schema lacks. The v1 capability and result schemas accept a fixed set of fields, so additional local scanner diagnostics and device identifiers stay in the station journal.

## Verify

From the station application directory:

```sh
.venv/bin/python -m unittest discover -s tests
npm run build --prefix frontend
```

To exercise the station against an actual LOS backend, use a disposable PostgreSQL database migrated to LOS revision `0015`. Install the LOS Python dependencies plus `httpx`, `numpy`, `opencv-python-headless` and `pyserial` into the isolated test environment. Point `LOS_CHECKOUT` at the upgraded LOS checkout and `LOS_CALL_TEST_DATABASE_URL` at the disposable database.

```sh
/path/to/test-venv/bin/python tests/verify_remote_audit_los.py
```

The round-trip test uses authenticated HTTP and real PostgreSQL, synthetic scale and camera inputs, and a simulated LiveKit presence check. It exercises chat, telemetry, packet lookup, original image uploads, restart recovery after a lost response, and selected-reading weight verification.

An Ubuntu 22.04 smoke test started the bundled launcher, loaded the operator UI, and shut down cleanly. A separate audit against disposable LOS captured and uploaded a 1080 × 1920 JPEG from the connected camera and published three-decimal gram telemetry from the Essae JX500. The two-device audio and video run, physical packet fixtures, scale interruption tests, and Windows acceptance still require a pilot station.

### Hardware acceptance checklist

- [ ] Repeat on Ubuntu and Windows with the installed camera, serial scale, microphone and speakers. Confirm normal outgoing and incoming calls, mute, audio device selection, full screen, and reconnect.
- [ ] Use a known reference weight. Check stable and unstable states on compatible hardware, unpowered or disconnected scale, stale sample expiry, and recovery with a fresh reading. Check the native precision used by the configured weight tolerance.
- [ ] Compare saved evidence dimensions with original camera dimensions. Confirm lighting, orientation, frame timestamps, and live-video continuity.
- [ ] Send English, Tamil, and Hindi instructions. Verify one notification per message, automatic display, and conversation history after a connection interruption.
- [ ] Verify barcode-only, OCR-only, QR-only, mismatched identifiers, low quality and multiple packets using the branch's packet model and identifiers.
- [ ] Interrupt the network during an upload, then reconnect during the call. Confirm that the action creates one LOS evidence item. End a call during inference and verify reservation cleanup and retention of any already-saved evidence.
- [ ] Run jewellery capture, pledge tare, release tare and report generation after the call clears. Record CPU, memory, camera FPS, LiveKit FPS, audio continuity, scan latency, upload latency, and telemetry frequency on both target Mini PC classes.
