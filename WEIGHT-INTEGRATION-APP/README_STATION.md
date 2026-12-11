# Pair and verify a device for Mock Demo LOS

## Install on the new device

Copy the entire `weightScaleinstall-flow` folder from USB to the device's local
disk and follow `README_FIRST.txt`. The application and model inference run
locally. The device needs network access to Mock Demo LOS to receive assignments
and send completed captures.

## Register the machine and assign its branch

1. Ask the Mock Demo LOS administrator to create a station record for the new
   device, associate it with the intended branch, and provide the registered
   machine ID, exact branch code, and a separate station token privately. The demo
   API exposes authenticated station check-in. The administrator handles station
   registration on the server. Keep the current station's enrollment on that device.
2. Stop the app on the new device while you set up the connection. In the
   installed `WEIGHT-INTEGRATION-APP` folder, run the pairing command for your OS.

   Ubuntu

   ```bash
   bash app.sh pair-los
   ```

   Windows PowerShell

   ```powershell
   py -3.10 scripts/setup_los_station.py
   ```

3. Enter the reachable LOS URL, station ID, branch code and token. On the
   demo WLAN the server is `http://192.168.29.57:8080`. On the demo direct
   Ethernet link use `http://192.168.1.1:8080` when configured for that network.
   On Tailscale use `https://los.tail3940d4.ts.net`.
   Use the demo with test evidence. The token is entered with input hidden and
   saved only after LOS accepts the station check-in. Ubuntu saves the profile
   under `~/.config/embsys-los` (or `$XDG_CONFIG_HOME/embsys-los`). Windows
   saves it under `%LOCALAPPDATA%\embsys-los`.
4. Start the app and open **Settings → LOS station**. Confirm the machine ID
   and that the app is waiting for an assignment. The branch shown is the one
   recorded at pairing. Confirm the branch and station online status in LOS.
   When the server includes a branch code in check-in, the app checks it
   against the configured branch before handling the assignment.
5. In LOS, open **Inspection** for the station. The running app sends
   application, camera, and scale diagnostics about every 15 seconds using
   the same station credentials. A connected button-triggered scale shows
   **Waiting** between readings.

To repeat the authenticated check, run `bash app.sh check-los` on Ubuntu or
`py -3.10 scripts/setup_los_station.py --check` on Windows. The check updates
the station heartbeat. Each station ID and token should be used by one device.
For login failures, have the LOS administrator verify the new enrollment.
For connection failures, test `/api/v1/health` on the chosen LOS URL from the
new device. Start the app again after changing the pairing.

## Add Tailscale to a station paired over the LAN

Connect the station to the same tailnet as the LOS server. From the installed
`WEIGHT-INTEGRATION-APP` folder, run the command for your OS.

Ubuntu

```bash
bash app.sh pair-los --add-fallback https://los.tail3940d4.ts.net
```

Windows PowerShell

```powershell
py -3.10 scripts/setup_los_station.py --add-fallback https://los.tail3940d4.ts.net
```

The command checks in over Tailscale with the saved station credentials before
saving that URL. Start or restart the app. It tries the saved LAN URL first
and uses the Tailscale URL when it cannot establish the LAN connection.

## Verify the camera, AprilTag and scale

1. Connect the camera and scale. In **Settings → Camera rotation**, apply the
   correct orientation. In **Camera flicker**, confirm a steady, clear image
   under the station's lighting.
2. With the tray in its working position, open **Settings → Testbed guide area**
   and select **Auto-detect and save marker**. Keep the full AprilTag visible.
   Fresh installs expect tag36h11 ID 1 at 10 × 10 mm. Confirm those values match
   the physical marker and verify a capture against an item of known size.
3. In **Settings → Weight scale**, apply the connected scale model. Set the
   scale to grams, zero the unloaded scale, and compare the live reading with
   a known reference weight. If it fails the station's tolerance, follow the
   scale manufacturer's calibration procedure and verify the reading again.
4. In Mock Demo LOS, open a test loan for the assigned branch and start
   jewellery capture on the new station. Confirm that the session shows the
   loan ID supplied by LOS. Complete the individual and group
   captures and confirm that the photos, weights and report arrive in LOS.
   Run a test pledge and release to validate the packet tare flow where needed.

## Refresh the station report in LOS

The station sends a new full session PDF with each confirmed pledge and release
tare result. The existing multipart result endpoint receives the tare photo plus
the `station_report` PDF file, referenced by `"station_pdf": "station_report"`
in the manifest. The pledge report includes the pledge evidence. The release
report includes both the pledge and release evidence. The PDF limit is 32 MiB.

Deploy LOS support before updating stations. LOS must accept the PDF as an
optional tare result field so older stations and already staged uploads can
still complete. Validate and store it with the tare result in the same
transaction, and keep identical upload retries idempotent. For the station PDF
download and the merged LOS report, prefer the PDF from the completed release,
then the completed pledge, then the original jewellery result. Invalidate any
cached merged report when a fresher PDF is stored.

For a completed loan that predates this change, download the latest PDF from
the original station's Reports screen and attach it to the latest completed
tare result through a LOS backfill. The original result endpoint treats a
changed submission for a completed job as a conflict.
