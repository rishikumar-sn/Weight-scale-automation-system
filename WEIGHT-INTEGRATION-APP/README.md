# Jewellery Capture

Cross-platform edge application for a rotated Full-HD USB camera, serial weighing
scale, jewellery analysis, and branded PDF reports. For Ubuntu deployment, see
the separate [Linux setup and operation guide](README_LINUX.md).

## Project layout

```text
assets/                 Company and client branding
backend/app/            FastAPI application
Classification/         SigLIP ONNX model, prompts, and correction gallery
Dimension/              Bangle and ring measurement
frontend/               React/Vite operator interface
models/detection/        OpenVINO INT8 bead detectors
models/packet/           Embsys, IIFL, and Manapuram packet label ONNX models
models/segmentation/     OpenVINO INT8 testbed, anomaly, and thread segmenters
StoneDetection/         Stone detection and weight estimation
reference/hardware/      Original camera, scale, and shutter scripts
scripts/                 Setup, launch, and regression helpers
data/                    Runtime settings, captures, metadata, and reports
run.py                   Production entry point
```

## Session capture and reports

In **Session Capture**, enter the Session ID and total number of jewels. Capture
and confirm one photo per jewel, from J1 through the declared count. Individual
analysis runs in the background. Once all individual photos are confirmed, you
can capture one or more group photos of the full set with the combined weight.
Group photos are recorded separately from the individual count and weight total.
**Finish Jewellery** waits for pending analysis and opens the session results.

In **Tare Weight**, select a session from the eligible list. Pledge tare can be
captured before, during, or after jewellery capture. Release tare is available
after a verified pledge tare and requires the same packet number.

Open **Reports** next to **Shut down** to search by Session ID or packet number
at `/reports` and view or download the PDF. The PDF lists the individual jewels in a table and records the group photos separately.
The PDF shows capture timestamps with their UTC offsets and includes the available
dimension, bead, and stone images. **Previous reports** opens earlier standalone
capture reports.

### Automatic capture video

Video recording is enabled by default in **Settings → Capture video**. When LOS
assigns a jewellery, pledge tare or release tare capture, the station silently
captures the session-start image and current scale reading and arms recording.
The operator uses the normal Capture button or ACZET transmit button.

On EMBSYS and Essae, recording starts on hand entry or a weight increase greater
than 0.010 g from the trigger reference. Removing a previously confirmed jewel
lowers the reference for the next placement. ACZET normally uses hand entry,
and can trigger on a weight increase when a new gram reading is transmitted
by its button. If a trigger has not fired, capturing the photo
starts recording. The starting reading is explicitly unavailable if the scale
has not supplied a fresh gram reading, and the image can still be retained.

Each individual jewel, group photo and tare has its own clip. Jewellery
recording stops when its review is confirmed, rejected or discarded. The next
capture arms independently and records only after its trigger, so ordinary
background analysis does not hold the previous video open. LOS tare recording
stops on confirmation or a failed scan. Standalone tare stops when its packet
photo is saved.

The station records raw AVI frames locally and uses bundled FFmpeg to encode
AV1 WebM in the background, with a two-pass bitrate budget and adaptive
resolution/frame rate to retain as much detail and duration as the size limit
permits. Each new compressed clip is less than **200,000 bytes**. Older saved AVI
clips remain playable. The initial image and weight are stored as session
evidence and displayed in the completed report, with video playback links.
The ordinary photos, weights and PDF upload to LOS without waiting for video.
As each clip completes compression, the station sends it and a newer loan report
through the separate LOS video-result endpoint. See
[station integration](README_STATION.md#delayed-video-and-report-updates).

## ACZET CG1003L

Select **ACZET CG1003L** in **Settings > Scale model** and apply. It uses
9600 baud; COM11 is the initial Windows preference. USB serial ports are
monitored until an ACZET packet identifies the scale, and the detected port and
USB identity are remembered. The connection remains open between button presses.

Close settings and open the assigned jewellery or tare capture. Video recording
arms automatically. Place the jewellery or packet and press the transmit/print
button. A clear-testbed reading is preserved if the scale already has one. Each valid packet freezes the
camera image and its reading together. Software capture is disabled for this
model. Jewellery capture continues through the usual classification,
foreign-object rejection, confirmation, and analysis flow. Presses during setup,
or processing do not replace the current review. During confirmation, another
button press recaptures directly and saves the previous review corrections.
A new press can also capture again from rejection, failure, or completed results.

The configured AprilTag must be detected for individual jewellery analysis. Group photos may be saved without a detected marker. Tare
captures do not require an AprilTag on any scale. The ACZET uses `models/segmentation/essaetestbed.xml` for its
testbed, with the circular-hole class ignored. Other scales retain their existing
segmentation rules. Signed readings retain their source unit. Capture is allowed only when the scale
reports grams (`g`); kg, mg, ct, GSM, and other units are blocked without taking
a camera snapshot. The UI asks the operator to change the weight scale mode to
grams and press its button again.

## Foreign-object rejection

After foreground candidate extraction, `models/segmentation/anomalies.xml` checks the raw camera
image for objects mixed with jewellery. Only object segmentation pixels inside
the detected testbed polygon count. Confidence thresholds are `foreign_obj=0.45`,
`plastic_packet=0.35`, and `paper=0.15`; the `jewellery` label does not reject a
capture. Any qualifying foreign object blocks confirmation and analysis and
shows a recapture-only screen. Missing models or capture masks block the check
rather than allowing an unchecked capture through. The model runs on CPU and is
loaded once on its first eligible capture.

## Printed-jewellery rejection

New jewellery captures now run the bundled CPU REAL/PRINT classifier after
anomaly, placement, thread/empty and foreground-support checks, and before
SigLIP jewellery-type classification. Each candidate supplies a tight crop
(10% padding) and context crop (40%) taken from the original camera pixels.
The classifier uses the same RGB letterbox/normalization as its training lab;
masked white-background cutouts are not its inputs.

If **any item is PRINT**, the entire capture is rejected. The operator sees
**Printed jewellery detected — recapture required**, the affected region and
only the Recapture action. Confirmation, corrections, gallery learning and
analysis cannot override that rejection. Mixed REAL/PRINT scenes are also
rejected. Uncertain predictions and unavailable/invalid verification require
recapture as well. Camera/scale capture controls, including ACCET's physical
scale button, retain their existing behavior.

The deployed assets are `models/classification/real-print-mobilenetv3.onnx`
and its `.json` metadata/checksum. No production import depends on
`experiment/`, torchvision or an external model download. The 224-pixel
MobileNetV3-Large checkpoint was trained on the reviewed enriched dataset;
validation selected 100% context weighting. Its initial 36-sample held-out
result was 21/21 REAL and 15/15 PRINT, with inferred source identities and
limited print-source variety. This is an initial model result rather than an
authenticity or material-purity guarantee. See [REAL_PRINT_INTEGRATION.md](REAL_PRINT_INTEGRATION.md)
for runtime policy, deployment and verification.

## First-time Windows setup

Open PowerShell in the project folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

The script creates `.venv`, installs the Python packages, installs the frontend
packages, and builds the production frontend.

## Normal operation: one command

The production backend serves both the API and the built frontend:

```powershell
.\scripts\start_backend.ps1
```

Open `http://127.0.0.1:5000` on the PC. Other devices on the same network use
`http://<PC-IP-ADDRESS>:5000`.

To close the backend, use **Shut down** in the top-right corner of the app. It
finishes the current request and safely releases the camera, scale, and analysis
resources before the process exits. The button is disabled while a capture or
analysis is running. `Ctrl+C` in the backend terminal uses the same cleanup path.

Only one backend process may run because it owns the camera and COM port. Open
the camera's **Settings** icon for flicker correction, camera areas and rotation. The
testbed is detected automatically; the marker search and lighting metering areas
can be drawn and saved while the live preview remains visible.

Under **Camera rotation**, select **Turn right (+90°)** or **Turn left (−90°)**
and click **Apply rotation**. These orientations are relative to the original
camera image and keep the full-resolution output at 1080 × 1920. The live view
updates without reconnecting the camera, and saved camera areas turn with the
image. The last applied rotation is restored on the next app launch.

The live feed is processed in the backend. Windows initially keeps the existing
90-frame rolling average and driver-managed exposure. Select **Average · 90
frames**, or another correction method, and click **Apply method** to save it.
The selected method is restored after shutdown, backend restart or reboot; the
average warms up with new frames before capture is enabled. This means 90 frames,
approximately 3 seconds at 30 FPS, rather than a 90-second averaging window.
Preview JPEG encoding runs on a separate
thread and discards older pending frames. The camera header shows the preview
frame rate; `/api/health` reports it as `camera.stream_fps` alongside the camera
processing rate (`camera.processed_fps`). The live JPEG preview is limited to a
960 pixel longest side by default, while saved captures retain the camera's full
resolution.

Lighting setup runs once when a method is applied or the camera reconnects.
Adaptive methods keep the exposure/filter chosen during that setup; placing
jewellery or changing lighting does not trigger repeated capture lockouts.
Click **Apply method** again to recalibrate for different lighting. Fixed methods
apply their correction without measuring flicker on every frame. Capture still
requires a connected camera with a current frame and an available scale.

### Weight scale selection

Open **Settings > Weight scale**, select **EMBSYS WM** (the original CH340
scale), **ESSAE JX500**, or **ACZET CG1003L**, then click **Apply scale**. Applying saves the model
in the current OS hardware profile and reconnects the serial reader immediately.
Startup restores that selection. Switching models preserves each model's serial
settings; existing installations keep EMBSYS WM selected by default.

Applying a scale also loads its testbed ROI model and releases the previous
model: EMBSYS uses `models/segmentation/testbed.xml`; ESSAE uses
`models/segmentation/essaetestbed.xml`. Captures restore the matching model
after startup. ESSAE fills gaps inside the platform mask, trims its outer edge
by 12 pixels, and excludes the detected `Circle` with a 12-pixel margin.
Excluded pixels are white and ignored throughout jewellery and foreign-object
analysis. Keep the circular hole visible: if it cannot be detected, capture
asks for a recapture instead of processing the hole as jewellery.

ESSAE uses the existing Arduino/USB decoder output at 115200 baud, including
lines such as `1026 ms WEIGHT = 3.640 g RAW: ...`. It ignores startup/debug
lines, handles fragmented lines, and displays both `g` and `ct` with three
decimal places. Jewellery and tare capture accept only grams. Attempting a
capture in `ct` shows **ct capture is not allowed**; the backend also rejects it.
Carat values are never stored as gram weights.

ESSAE first tries COM11 on Windows, then probes available serial devices for
valid ESSAE messages. Linux probes USB serial devices such as `/dev/ttyUSB*`
and `/dev/ttyACM*`. After receiving a valid reading it saves the port and, when
available, the USB serial identity. It reconnects automatically after unplugging,
missing readings, and port-number changes. Close the standalone ESSAE display
or any serial monitor before using this app, since only one process can own
the port. The scale status exposes the active port, last raw reading, errors,
and discarded-frame count through `/api/health` and `/api/live`.

### Windows and Linux hardware settings

Run `scripts/start_backend.ps1` on Windows and `bash app.sh start` on Linux.
The backend selects the hardware profile using the operating system. Settings
are saved atomically in `data/settings/app.json`, under
`hardware_profiles.windows` and `hardware_profiles.linux`; each holds its own
`camera` and `scale` configuration. The original settings migrate automatically
on first startup, retaining the Windows COM port, averaging and camera settings.
Older top-level `camera`/`scale` entries are retained for reference; after migration,
edit the active profile or use the settings panel to change hardware settings.
Camera areas, analysis settings and AprilTag calibration remain shared.

Linux starts with the developed 50 Hz, fixed 1/100 s camera preset, brightness
96 and no software averaging. Its scale port defaults to automatic discovery;
set `hardware_profiles.linux.scale.port` to a persistent `/dev/serial/by-id/...`
path when required. Linux-only exact/adaptive shutter options appear only on
Linux. Windows keeps DirectShow with Media Foundation fallback and its existing
Logitech exposure settings. Changes on one OS do not reset the other OS's saved
method or serial port.

The developed UI, full-frame bead model input, and result-image layout are
included. Result images keep every jewellery row, growing vertically when needed
instead of cutting off entries after the available space is filled.

## Tare packet identifiers and replay

Tare captures use the same full-resolution processed camera frame as jewellery
captures, including the active Windows or Linux exposure, rotation, flicker
correction and averaging settings. The result image confirms verification when
the decoded barcode or QR code matches the printed packet ID.

The packet scanner accepts the original 7- or 8-digit numbers and alphanumeric
IDs of 7 to 32 characters, including separators `-`, `/`, `.`, and `_` (for
example, `EKM9005L-00001659`). Code decoding, OCR and comparison use the same
validation. Letters, case, separators and leading zeros are preserved; OCR
spacing and typographic dashes are normalized. A match requires independent
code and OCR readings of the complete ID. Characters such as `O` and `0`
are never substituted to force a match.

Replay saved captures through the production detector and readers:

```powershell
.\.venv\Scripts\python.exe scripts\replay_packet_sessions.py "D:\path\to\session1" "D:\path\to\session2" --expect "EKM9005L-00001659"
```

`--expect` is optional and only checks the final results. Review images, input
crops, before/after JSON and timings are saved to `data/audits/packet-replay/`;
source session files are not modified. Deploy the updated backend files and
restart the backend on other capture devices to use the expanded ID support.

## Lite inference

Lite uses the local SigLIP2 **Patch32-256** vision encoder, the matching jewelry
and foreign-object prompt embeddings, and the Patch32 correction gallery.
The six detection and segmentation models use OpenVINO INT8. The jewel/thread
classifier, REAL/PRINT model, and packet label detector use the original ONNX assets.

Stone analysis uses the median color of candidate regions in the original
masked crop. The default color-only mode marks ambiguous evidence as uncertain.
Enable stone weight estimation under **Settings > Stone analysis** for a
single jewel to run the detailed area, risk, and weight analysis.

## Packet tare captures

The **Tare Weight** tab supports pledge and release captures for eligible sessions. Each capture uses the
camera frame and current scale reading, detects the packet label, reads the printed
packet number with PaddleOCR, and decodes its Code128 barcode or QR code.
Pledge and release accept a packet ID from either reader. The result shows
which reader supplied the ID and marks a match when both readings agree.
Conflicting IDs require a new scan. Release also requires the packet ID to match
the saved pledge. For LOS uploads, the server must accept the single-read
result and a missing value for the unread field.

In **Settings > Packet scanner**, choose **Embsys packet**, **IIFL packet**,
**Manapuram Packet**, or **FED Bank packet**, then select **Apply packet model**.
FED Bank uses a QR code and compares its packet ID with the printed ID read by PaddleOCR. The next tare capture
uses the applied model, and the backend loads that model again at startup.
Existing installations default to Embsys. All models use the bundled PaddleOCR
and code readers.

Packet OCR is limited to four CPU threads by default so a tare scan leaves
capacity for the live camera. Set `PADDLE_PDX_CPU_NUM_THREADS` before starting
the backend to choose another limit.

## Frontend and backend separately for development

Terminal 1 — backend and API:

```powershell
.\scripts\start_backend.ps1
```

Terminal 2 — frontend development server:

```powershell
.\scripts\start_frontend.ps1
```

Open `http://127.0.0.1:5173`. Vite forwards API, video, logo, and WebSocket
requests to the backend on port `5000`.

After changing frontend code, rebuild the production UI with:

```powershell
npm run build --prefix frontend
```

## Manual commands

If PowerShell scripts are not desired:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm ci --prefix frontend
npm run build --prefix frontend
python run.py
```

## Linux setup

Follow [README_LINUX.md](README_LINUX.md) for system packages, model transfers,
and camera/scale permissions. Then use this single Linux launcher:

```bash
# Install once (or repair/reverify):
bash app.sh install

# Start the installed application every day:
bash app.sh start
```

`app.sh install` installs and verifies dependencies, then exits. `app.sh start`
starts the backend and UI without package installation, builds, or installation
OCR/model tests. The launcher selects the offline bundle automatically when present.
The backend serves the built UI and API together on port 5000.

`app.sh` is the only application launcher. Running `bash app.sh` without an
argument also starts the backend. The previous launcher scripts have been removed.

The Linux camera backend uses V4L2. The scale service automatically searches
serial devices, including CH340 adapters. The edge PC must continue to own the USB
devices even when completed sessions are later synchronized to a cloud server.

## Runtime notes

Finger rings are capture-only: dimension, bead, and stone analysis are disabled,
including for queued captures carrying an older analysis route. Bangles retain
OD/ID measurement. Other measurement failures remain analysis warnings.

Result images enlarge small crops by at most 2x and leave space around the jewel.
Stone exports use the selected jewel mask to hide surrounding objects. Stone
markings are explained in a small neutral footer; dimension exports omit notes.

Stone refinement rejects neutral regions whose original pixels are predominantly
dark, saturated gold, including gold recesses with small glare highlights. This
prevents edge enclosure and low LAB chroma from turning warm metal shadows into
stones. Image analysis cannot guarantee zero false detections for every capture;
neutral cavities and black stones can have indistinguishable pixels.

- Default camera: index `0`, 1920x1080 at 30 FPS, displayed with 270-degree rotation.
- Default scale: automatic USB discovery on Windows and Linux at 9600 baud;
  CH340 devices are preferred during auto-detection.
- Inference always uses CPU. Requirements pin the CPU-only PyTorch wheel and
  use the CPU ONNX Runtime and PaddlePaddle packages; CUDA is not required.
- Runtime captures and reports are written under `data/sessions/`.
- Saved camera areas and device settings are stored in `data/settings/app.json`.
- One capture may contain multiple jewels. Keep a visible background gap between
  jewels so Otsu component separation can assign one box, class, and analysis
  result to each item. Bangles receive OD/ID analysis, finger rings skip analysis,
  and other jewel types receive their configured bead/stone analysis independently.

### Bead analysis

`models/detection/bead_finder.xml` is an Ultralytics detector. The backend reads
its `imgsz` metadata and input tensor dimensions instead of assuming a fixed
resolution, and uses a `0.35` confidence threshold. Each accepted box is counted
directly; there is no secondary MobileNet verifier.

When AprilTag calibration is available, bead size is reported from the geometric
mean of the calibrated box width and height: tiny below 3 mm, small from 3 mm to
below 6 mm, and large from 6 mm. Color uses one HSV conversion and at most a
24x24 inner-ellipse sample per bead. The result also reports continuous/repetitive,
well-spaced, or mixed spacing based on box-size and nearest-neighbor consistency.

## Regression checks

```powershell
python -m pytest StoneDetection/test_stone_analysis_v2.py -q
python scripts/reference_pipeline_smoke.py "D:\path\to\runtime_sessions\session_name"
```

## Jewellery classifier calibration

Button/coin batteries are checked through dedicated foreign-object text prompts
on the natural camera crop before segmentation. A rejection requires similarity
of at least 0.11, a margin of at least 0.03 over every jewellery class, and gold
similarity below 0.06. This check does not use the correction gallery. Keep the
raw crop check: isolated masks can remove the solid battery face and resemble
a finger ring. Broad silver colour or a missing ring hole alone is insufficient
to reject jewellery.

Replay battery checks and inspect individual ring prompt similarities with
`python scripts/evaluate_button_battery.py`. Reports go to
`data/audits/battery_cell_20261013/`; sessions and corrections are not modified.
The eight reviewed battery captures are views of one test object; broader
reliability still needs independent batteries and jewellery samples.

Production choices are intentionally limited to Bangle, Bracelet, Chain / Necklace,
Mattal, Earrings / Nosepin, Finger Ring, Other Gold Jewellery, and Not Gold Jewelry.
Legacy labels are canonicalized when the correction gallery is loaded.

Build a deterministic 70/30 calibration/validation split, reject folder/filename
mismatches, add only calibration ROIs to the gallery, and write a held-out report:

```powershell
python scripts/calibrate_jewelry_classifier.py `
  --dataset-root "C:\path\to\UniversalDatasetCollector" `
  --output "data\classification-evaluation\calibrated_report.json" `
  --build-gallery `
  --historical-root "data\sessions"
```

Use `--disable-gallery` to measure SigLIP prompts alone. The script groups `_full`
and `_roi` files by capture ID, uses both as calibration views, and still counts
the pair as one sample. Validation uses ROI by default; pass `--image-kind full`
for the separate full-frame robustness check.

## Capture model settings

Open **Settings > Models** to enable or disable individual capture checks.
Click **Apply models** to save; the next capture uses the updated settings.
See [MODEL_SETTINGS.md](MODEL_SETTINGS.md) for available switches and dependencies.

## Coin/bar and rejection updates — 11 November 2026

The active six-class anomaly model recognizes jewellery, coin, bar, foreign objects,
paper and plastic packets. Coins and bars use a 0.50 detection threshold and must
match one separate foreground object. They retain REAL/PRINT verification, skip
jewellery classification and jewellery-specific analysis, and display a manual
gold-content verification warning in the review, final result and PDF.

Rejected captures now show matching region tags, locations and reasons in the UI
and evidence image. The corrected REAL/PRINT weights retain the 0.50 threshold
and ±0.05 uncertainty band. See [COIN_BAR_MODEL_INTEGRATION.md](COIN_BAR_MODEL_INTEGRATION.md),
[REJECTION_RELIABILITY_20261110.md](REJECTION_RELIABILITY_20261110.md), and the
[local import report](../testing/usb-import-20261111/report.md).
