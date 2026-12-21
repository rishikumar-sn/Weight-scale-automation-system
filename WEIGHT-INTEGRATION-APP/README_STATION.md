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

## Delayed video and report updates

The station automatically arms recording when LOS assigns a jewellery, pledge
tare or release tare capture. It captures the starting image and available
scale reading silently. Hand entry or a weight increase greater than 0.010 g
starts recording on continuous scales. ACZET normally uses hand entry and
can also trigger on a newly transmitted gram reading. A separate clip is
recorded for each individual jewel, group photo and confirmed tare. The clip
stops at confirmation, and the next jewellery capture arms independently.

The existing `POST /api/v1/station/jobs/{job_id}/result` receives the photos,
weights, manifest and session PDF as soon as the operation is confirmed, even
if compression is pending or video was unavailable. The station uses AV1 WebM,
two-pass bitrate control and adaptive spatial/temporal resolution to produce
new videos smaller than **200,000 bytes**. Previously saved compressed AVI clips
also remain supported.

As videos finish compression they are queued for a second multipart upload, in
batches of up to 100. The durable outbox retains each payload until LOS
acknowledges it, including across restart. Failed compression/delivery retries
automatically without blocking ordinary captures.

### LOS endpoint to implement

Add `POST /api/v1/station/jobs/{job_id}/video-result` using the same
`X-Station-ID` and `Authorization: Bearer ...` headers as the original result.
The job must already be completed and belong to the authenticated station.
Use its own jewellery, pledge or release job ID, associating all videos with
the same loan record.

The request is `multipart/form-data` with JSON text field `manifest`, one
compressed video file part per entry in `videos`, and the updated PDF part
`station_report`. For example, a jewellery video update:

```json
{
  "job_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
  "report_revision": 2,
  "report_stage": "jewellery",
  "station_pdf": "station_report",
  "videos": [
    {
      "capture_id": "20261221_105500_a1b2c3d4",
      "photo": "item_1",
      "video": "item_1_video",
      "format": "webm"
    }
  ],
  "report_video_refs": [
    {"job_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", "video": "item_1_video"}
  ]
}
```

For a pledge or release tare job the `photo` reference is `pledge_photo`
or `release_photo` and its video field is `pledge_photo_video` or
`release_photo_video`. The multipart video file name is the field value plus
`.webm`, with MIME type `video/webm` and AV1 video. Older staged recordings may
use `format: "avi"` (or omit the format), `.avi` filename and
`video/x-msvideo`. Accept new WebM files below 200,000 bytes and legacy AVI
files below 500,000 bytes. The PDF is `station_report.pdf`, MIME type
`application/pdf`. The 32 MiB PDF limit and 256 MiB multipart limit still apply.

Implementation requirements for LOS:

- Resolve the `photo` against the original accepted result of the specified
  job. Store the video against that individual jewel, group photo or packet
  tare, using the job ID and video field as its unique identifier. Relate every
  operation's videos to the same loan. Validate codec/container, size and
  multipart field references.
- Preserve the original accepted job, weights and photos. Store new videos
  and the replacement report together, retaining all previously received clips.
- Store `report_revision` per job (initial PDF is revision 1). Accept an
  identical retry of a processed revision and return the same acknowledgement.
  Reject conflicting content for the same revision and out-of-order revisions.
- `report_stage` identifies the latest confirmed tare stage included in the
  PDF, one of `jewellery`, `pledge`, or `release`. `report_video_refs` lists
  all delivered videos referenced by that report, including videos from other
  jobs belonging to the loan. Prefer reports covering the latest completed
  stage and the fullest set of delivered video associations. A delayed retry of
  an older staged report must preserve newer report content and videos already
  received. Invalidate cached merged PDFs and regenerate the LOS report/video
  register from the latest stage and all stored video associations.
- Provide authenticated playback/download per capture at
  `GET /reports/station-jobs/{job_id}/videos/{video_field}`. Station PDFs link
  to this browser route on the paired LOS origin. Verify the logged-in user's
  loan access. Use native AV1 WebM playback on supported browsers, with a
  download or compatible playback option for legacy AVI/older browsers.
- Return HTTP 200 only after durable storage:

```json
{
  "job_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
  "accepted": true,
  "report_revision": 2
}
```

Until this endpoint is deployed on the LOS server, ordinary jewellery and tare
results continue using the existing API. The station retains compressed video
updates in its outbox and retries the follow-up endpoint.
