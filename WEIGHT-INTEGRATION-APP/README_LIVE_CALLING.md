# Live Video Calling on a Weight Scale station

Calling is part of the station application and uses its existing enrollment. The physical station browser captures and plays audio. Python publishes video from testbed frames captured by `CameraService`. The application continues station check-ins during calls. With compatible LOS and station configuration, administrators can open a [remote audit](README_REMOTE_AUDIT.md) during an active call.

## Enable on a paired station

1. Deploy the LOS release with the [live calling API](https://github.com/rishikumar-sn/Weight-scale-LOS/blob/main/docs/live-calling-api.md) and enable calling and the central LiveKit service using the [LOS deployment guide](https://github.com/rishikumar-sn/Weight-scale-LOS/blob/main/docs/live-calling-deployment.md). The contract was verified against LOS commit `732672b`.
2. Confirm the existing enrollment has the correct machine and branch. For calling, pair with a trusted HTTPS LOS URL or configure an HTTPS fallback on the current enrollment. Station calling uses the encrypted URL even when ordinary check-in works over a direct LAN HTTP link.
3. In the station's `WEIGHT-INTEGRATION-APP` directory, install the optional dependencies into the environment that runs the station. The supplied offline installer is sufficient for ordinary capture. Install these additional wheels from an approved package source or wheelhouse before enabling calls.
4. Start the station. In the browser running on the physical station, open `http://127.0.0.1:5000` and select **Live Video Calling**. In **Audio settings**, select and test microphone and speaker devices.

Ubuntu

```bash
.venv/bin/python -m pip install -r requirements-live-calling.txt
./app.sh start
```

Windows PowerShell, using the station virtual environment

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-live-calling.txt
$env:LIVE_CALLS_ENABLED = "true"
.\.venv\Scripts\python.exe run.py
```

For a source checkout, rebuild the bundled frontend with `npm ci --prefix frontend` and `npm run build --prefix frontend` after frontend changes. The Linux `app.sh` launcher enables calling by default. For other launchers or services, set the flag in the environment of the process that runs the station. Set it to `false` and restart to disable calling. A persisted call reservation still reconciles after a restart.

The browser must run on the physical station because audio devices belong to the computer running the browser. The paired application binds to loopback. Live calling requires same-origin loopback access. A browser running on another computer cannot use the Mini PC's devices through the station web server.

| Station environment setting | Default | Behavior |
|---|---|---|
| `LIVE_CALLS_ENABLED` | On with `app.sh`, off with direct Python startup | Requires calling to be enabled in LOS as well |
| `CALL_VIDEO_WIDTH` | 1280 | Output canvas width in pixels, adjusted to an even value |
| `CALL_VIDEO_HEIGHT` | 720 | Output canvas height in pixels, adjusted to an even value |
| `CALL_VIDEO_FPS` | 20 | Maximum capture rate of the LiveKit publisher |

The publisher preserves aspect ratio, letterboxes the frame as needed, and targets 1.5 Mbps. LOS sets ringing, connection, reconnect and heartbeat timing. The station discontinues media after a 20-second loss of media authorization and reconciles the local reservation with LOS. Any available speaker output dropdown depends on browser support. With the system default selected, Windows or Linux controls the output device.

## LOS contract and recovery

The station advertises `backend_camera`, posts `local-ready` with the server's `reservation_generation`, and issues one station UI media grant to the operator tab. It reports actual LiveKit camera publication and administrator audio subscription with the corresponding track IDs. LOS WebSocket messages trigger a refresh of the authoritative `/current` endpoint. Periodic REST refresh covers missed events. The local calling socket is separate from LiveKit signaling.

The station saves the call and reservation generation until teardown is acknowledged. After a station restart, unowned accepted media is ended, and incoming ringing calls still require an operator action. A station whose camera is disconnected during teardown remains reserved until the camera is healthy and LOS acknowledges cleanup. For outgoing calls, history uses the target administrator group. The current LOS contract supplies the caller's name for inbound calls without an administrator-role field, so inbound history displays the caller name and callbacks are offered for known outgoing groups. Before the first recorded call, the station displays its host name and enrollment branch code when LOS display names are unavailable.

## Physical acceptance on a test enrollment

Use a separate LOS browser for the administrator, preferably on another device. Open the station UI on the actual Mini PC. Use a testbed and fictional loan records for coexistence checks.

| Area | Expected behavior |
|---|---|
| Station calls | Call Branch Admin and Super Admin. Cancel during ringing. Allow one request to time out and confirm that Call Again creates a different call ID. |
| Incoming calls | Call the station from LOS while the capture view is visible. Decline once, accept once, and confirm the countdown comes from LOS. |
| Media | The administrator sees the station camera, both people hear one another, and only the camera participant publishes video. Cover the camera to verify that the administrator sees the expected feed. |
| Controls | Mute and restore the microphone and speakers independently. Test another input and supported output. Toggle full screen at 1366×768 and 1920×1080 and confirm the call continues. |
| Devices and permissions | Deny microphone permission, block autoplay, and unplug and reconnect a USB microphone and speaker. Confirm the messages and default device behavior. Unplug the camera and confirm the station reports lost video. Reconnect it and verify that normal camera preview and release of the reservation recover. |
| Network and restarts | Disconnect the station network briefly and reconnect within the LOS grace period. Repeat with a longer outage, test an outage during ringing, refresh the operator tab, open a duplicate tab, and reboot during a call. Confirm that both station streams stop when authorization ends and the station becomes available only after cleanup. |
| Loan coexistence | Verify that jewellery capture, pledge tare, release tare, report generation and cancellation cleanup retain their reservation when a call arrives. Try assigning a job during ringing and during an active call. Repeat with near-simultaneous actions and complete the three loan workflows after calling. |
| Mini PC load | Compare CPU, resident memory, camera and preview FPS, and LOS-side media latency against the idle baseline on the target i3/i5 devices. Adjust only the call video settings if needed. |

Run the station regression suite from `WEIGHT-INTEGRATION-APP` with `.venv/bin/python -m unittest discover -s tests -v`. The live-calling tests use temporary station state and a controlled LOS test double for reservation races, session recovery, expiry, and route checks.
