WEIGHT SCALE FLOW - OFFLINE STATION INSTALL

Copy the entire weightScaleinstall-flow folder from USB to local disk.
Keep offline and WEIGHT-INTEGRATION-APP together.

Ubuntu 22.04 / 24.04 / 26.04 x86_64
1. Open a terminal in WEIGHT-INTEGRATION-APP.
2. Run bash scripts/install_ubuntu_system_offline.sh.
3. Log out and back in to activate camera and serial permissions.
4. Run bash app.sh install.
5. To pair this device with Mock Demo LOS, run bash app.sh pair-los.
6. Run bash app.sh start and open http://127.0.0.1:5000.

Windows 10/11 x64
1. Copy to a short local path such as D:\WSFlow.
2. Install offline\installers\python-3.10.11-amd64.exe with launcher and pip.
3. Install offline\installers\vc_redist.x64.exe if needed.
4. Open PowerShell in WEIGHT-INTEGRATION-APP and run:
   Set-ExecutionPolicy -Scope Process Bypass
   .\scripts\setup_windows_offline.ps1 -VerifyModels
   py -3.10 scripts/setup_los_station.py
   .\scripts\start_windows_offline.ps1
5. Open http://127.0.0.1:5000.

The LOS administrator assigns the new machine ID and branch and issues a
separate token. The app can also run in standalone mode before pairing.
Follow WEIGHT-INTEGRATION-APP/README_STATION.md for pairing, AprilTag,
camera and scale checks, and the first test capture through Mock Demo LOS.
See WEIGHT-INTEGRATION-APP/README_OFFLINE.md for installer details.

Optional bundle verification before installation, if Python 3.10+ is available:
  python3 WEIGHT-INTEGRATION-APP/scripts/verify_bundle_integrity.py
On Windows use py -3.10 in place of python3.
