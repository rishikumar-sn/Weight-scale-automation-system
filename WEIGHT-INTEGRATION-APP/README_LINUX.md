# Jewellery Capture on Ubuntu

Deployment target: Ubuntu 22.04 or 24.04 LTS, 64-bit x86 PC, Python
3.10–3.12, and Node.js 22 LTS (22.12 or newer). The backend uses CPU inference
and V4L2 for the USB camera. ARM/Raspberry Pi needs separately verified wheels
and models. Linux hardware operation must be verified on the target machine.

On Ubuntu 26.04 LTS x86_64, use the [offline USB installation](README_OFFLINE.md)
with its bundled Python 3.10 and version-matched system libraries.

This parent project now contains the Linux developments and Windows support.
Use `bash app.sh start` on Linux and `scripts/start_windows_offline.ps1` on Windows.
Hardware settings persist separately in `data/settings/app.json` under
`hardware_profiles.linux` and `hardware_profiles.windows`. See the
[hardware settings guide](README.md#windows-and-linux-hardware-settings) before
editing a saved camera or serial setting; older top-level hardware entries are
retained as migration references, rather than the active configuration.

The Linux default retains the developed 50 Hz, manual 1/100 s shutter and tone
controls (brightness 96), with a single frame. Apply a flicker method in the
camera's Settings panel to save a different method across backend restarts.
Exact/adaptive shutter controls require Linux V4L2. The launcher prepares the
account's persistent `dialout` membership and activates it for the backend;
it may request sudo on first use. The serial port starts with automatic
discovery. Set `hardware_profiles.linux.scale.port` to a persistent
`/dev/serial/by-id/...` path if multiple USB serial devices are connected.

For ESSAE JX500, choose **Settings > Weight scale > ESSAE JX500 > Apply scale**.
The app saves the Linux selection, reads the Arduino/USB decoder at 115200 baud,
auto-discovers `/dev/ttyUSB*` and `/dev/ttyACM*` ports, and reconnects after
unplugging or port-number changes. Both grams and carats display live; jewellery
and tare captures require grams. See [scale selection](README.md#weight-scale-selection).

For **ACZET CG1003L**, select it under **Settings > Weight scale** and apply.
Close settings, choose jewellery or tare, set the scale to grams, and press its
PRINT/send button. The app listens at 9600 baud, identifies the USB port from the
first valid packet, and freezes the camera image with that reading. The port stays
open while the scale is silent; each new button press triggers a capture when the
selected workflow is ready. Jewellery capture requires a visible AprilTag.
Reconnection scans the available USB ports again, so changing ttyUSB numbers
needs no manual edit.
The saved internal model key remains `accet_cg1003l` for Windows compatibility.

The old bead detector (`beadfinder_old.onnx`) uses confidence 0.50; the newer
`bead_finder.onnx` retains 0.35.

## 1. Install system dependencies

Run these commands on the Ubuntu PC:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-dev build-essential \
  git git-lfs curl ca-certificates v4l-utils util-linux \
  libgl1 libglib2.0-0 libgomp1 fonts-dejavu-core \
  libxkbcommon-x11-0 libxcb-xinerama0 libxcb-cursor0
```

Install Node.js 22 LTS from your preferred Node installer, then check:

```bash
python3 --version
node --version
npm --version
```

The locked Vite version requires Node 20.19+ or 22.12+; the older Node package
included with some Ubuntu releases is insufficient. The setup script checks
this before installation. The app imports OpenCV without opening a desktop
window; the listed shared libraries support its non-headless wheel. Keep one
OpenCV distribution in the environment to avoid conflicting `cv2` packages.

References: [PaddlePaddle Linux installation](https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/linux-pip_en.html)
and [Transformers installation](https://huggingface.co/docs/transformers/v5.15.0/en/installation).

### CPU-only dependencies

`requirements.txt` pins `torch==2.13.0+cpu` from the official
[PyTorch CPU wheel index](https://pytorch.org/get-started/previous-versions/).
The `+cpu` pin prevents pip selecting a CUDA build on Linux. `onnxruntime` and
`paddlepaddle` are the CPU packages. No NVIDIA driver, CUDA toolkit, cuDNN,
TensorRT, or GPU packages are needed. All application ONNX sessions and PaddleOCR
explicitly use CPU, even if GPU hardware is present.

Setup runs `scripts/verify_cpu.py` to reject GPU builds and NVIDIA dependencies.
For an existing environment with CUDA packages, stop the backend, move `.venv`
aside (for example `mv .venv .venv.previous`), and rerun `bash app.sh install` to
create a clean CPU environment. Installing requirements does not remove leftover
GPU dependencies from an old environment. Verify manually with:

```bash
.venv/bin/python scripts/verify_cpu.py
```

## 2. Transfer source and model assets

Clone the project or copy it to a directory owned by the deployment user, for
example `~/WEIGHT-INTEGRATION-APP`. Preserve the exact capitalization of paths
such as `Classification`, `Dimension`, and `StoneDetection`.

Do **not** copy Windows `.venv`, `frontend/node_modules`, or `frontend/dist`.
Linux must create its own virtual environment and native npm dependencies.
If a Windows `.venv` is present, move it aside before setup; the script rejects it.
On a Git clone, also run:

```bash
git lfs install
git lfs pull
```

A Git clone alone is insufficient: several production assets are ignored by Git.
Copy these from the working Windows deployment, preserving their paths:

| Path | Purpose |
| --- | --- |
| Patch32 vision encoder, local preprocessor, embedding caches, and correction gallery in Classification/ | Offline SigLIP2 Patch32-256 classification |
| OpenVINO XML, BIN, and YAML sidecars in models/detection/ and models/segmentation/ | Six CPU INT8 models |
| ONNX models in models/classification/ and models/packet/ | Jewel/thread, REAL/PRINT, and packet label detection |
| assets/ and Classification prompt JSON files | Branding and classifier prompts |
| data/settings/app.json | Optional existing camera areas, calibration, and settings |

The Lite offline bundle includes the matching model assets and both platform
wheel sets. The launcher checks for missing or empty assets before startup.
PaddleOCR uses the bundled local recognition assets in offline mode.

Existing Windows capture manifests contain absolute Windows artifact paths.
Copying `data/app.db` and `data/sessions/` alone does not migrate historical
image/report references to Linux; retain a backup and migrate those paths
separately if old captures must remain accessible. New Linux captures use Linux paths.

## 3. Give the deployment user access to USB devices

Run as the account that will operate the application:

```bash
sudo usermod -aG video,dialout "$USER"
```

Log out and back in for group membership to take effect, then inspect devices:

```bash
id
v4l2-ctl --list-devices
ls -l /dev/video* /dev/ttyUSB* /dev/ttyACM* /dev/serial/by-id/ 2>/dev/null
```

Stop the backend before editing `data/settings/app.json`. Set `camera.index`
to the number of the camera's capture device (`/dev/video0` means `0`); a camera
can expose multiple video nodes. Check supported formats with:

```bash
v4l2-ctl -d /dev/video0 --list-formats-ext
v4l2-ctl -d /dev/video0 --list-ctrls
```

Prefer an explicit persistent scale port, for example:

```json
"scale": {
  "port": "/dev/serial/by-id/usb-YOUR_SCALE_ADAPTER_ID",
  "baud_rate": 9600
}
```

Use the actual symlink from the device listing. `/dev/ttyUSB0` and `/dev/ttyACM0`
also work but their numbers can change after reboot. A persistent by-id/by-path alias is
retried on disconnect. Numbered ttyUSB/ttyACM ports are rediscovered using the
saved USB identity when available.
An empty port enables automatic selection (CH340 preferred, otherwise the first
serial device). A copied `COM12` setting also falls back to detection on Linux.
Use an explicit path when multiple serial devices are connected.

The backend sets exposure through `v4l2-ctl`. Logitech Options+ settings from
Windows do not transfer. Unsupported camera controls are reported as `false` in
`camera.exposure.controls` at `/api/health`; verify brightness and flicker on the
target camera. Close other camera/serial applications before launch.

## 4. Set up and start

From the project directory:

```bash
# Install once, or repair/reverify the installation:
bash app.sh install

# Start the installed application every day:
bash app.sh start
```

`app.sh install` creates `.venv`, installs Python requirements, checks dependency
metadata, builds the frontend, and exits without starting the server. For an
offline bundle it uses the bundled dependencies and frontend and runs the
installation model/OCR checks. Installation failures stop the script. Complete
the system-package prerequisites above first.

Choose another supported Python for an online installation with
`PYTHON_BIN=python3.11 bash app.sh install`. An existing Linux environment is reused.

`app.sh start` starts the backend and opens the UI. It does not install
packages, rebuild the frontend, or run installation smoke tests. The launcher
automatically selects the offline bundle when present.

`app.sh` is the only application launcher. Running `bash app.sh` without an
argument also starts the backend. The previous launcher scripts have been removed.

For a new EMBSYS LOS station, follow [Pair and verify a device](README_STATION.md).
Existing stations can keep their `~/.config/embsys-los/server-url` and
`station-token` files. With a custom `EMBSYS_LOS_TOKEN_FILE`, put `server-url`
beside that file. Restart the station after changing its connection settings.

The script locates the project relative to itself, so it also works when
called by absolute path from another directory. Run as the deployment user,
without `sudo`. Keep the project and model cache directories writable because
the app saves captures, settings, classifier caches and learned corrections.

Open **http://127.0.0.1:5000**. In standalone mode, other devices on the local
network can use `http://<UBUNTU-PC-IP>:5000` if the host firewall permits it.
In LOS mode, the station UI is available on the station PC. The backend serves
the compiled UI and API together.
Use this on a trusted local network; Internet exposure requires a separate
authenticated reverse-proxy deployment.

Use **Shut down** in the app or `Ctrl+C` in the terminal to release the camera
and scale safely. Keep one backend process; do not use Uvicorn reload or multiple
workers with shared USB devices. The launcher's lock prevents duplicate launches
through this script for the same checkout; it cannot guard manual `python run.py`
launches or another checkout.

After frontend changes in an online installation, rerun `app.sh install` or build with
`npm run build --prefix frontend` before restarting the backend. Environment
options such as `JEWELLERY_CLASSIFIER_MODEL` can be exported before either
launcher. `JEWELLERY_ONNX_PROVIDERS` no longer overrides CPU inference.
The launchers do not automatically read `.env`.

## 5. Verify the target PC

```bash
curl --fail http://127.0.0.1:5000/api/health
```

`ok: true` means the API is alive; also inspect the camera and scale status/error
fields and confirm `scale.connected` is true. Open the UI, save the jewellery and
marker areas, verify AprilTag calibration, take a jewellery capture and a packet
tare capture, and open the generated result image and PDF. Confirm weight units,
camera orientation, dimensions, barcode/OCR results and report timestamps.
Set the Ubuntu timezone/time synchronization appropriately before production use.

Optional automated regression checks (no physical USB devices required):

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests backend/tests StoneDetection/test_stone_analysis_v2.py -q
```

If the camera/scale cannot open, check group membership, device permissions and
other programs using the device. If `cv2` cannot import, verify the shared
libraries in step 1. If native Python packages have no compatible wheel, confirm
the interpreter is 64-bit Python 3.10–3.12 on x86_64. This deployment has not been
validated for Ubuntu 26.04's default Python or ARM devices.
