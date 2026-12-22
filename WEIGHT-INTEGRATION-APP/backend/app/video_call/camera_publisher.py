"""Send current testbed frames through the camera-only LiveKit participant."""
from __future__ import annotations

import asyncio
import os
from time import monotonic

import cv2
import numpy as np

from ..services.los_station import LOSResponseError


def bounded_setting(name, default, minimum, maximum):
    try:
        return max(minimum, min(maximum, int(os.getenv(name, str(default)))))
    except ValueError:
        return default


def format_frame(frame, width, height):
    source_height, source_width = frame.shape[:2]
    ratio = min(width / source_width, height / source_height)
    scaled_width = max(1, round(source_width * ratio))
    scaled_height = max(1, round(source_height * ratio))
    scaled = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    left = (width - scaled_width) // 2
    top = (height - scaled_height) // 2
    canvas[top:top + scaled_height, left:left + scaled_width] = rgb
    return canvas.tobytes()


class CameraPublisher:
    def __init__(self, camera, grant, changed):
        self.camera = camera
        self.grant = grant
        self.changed = changed
        self.connection = "connecting"
        self.sid = None
        self.latest = 0.0
        self.width = bounded_setting("CALL_VIDEO_WIDTH", 1280, 320, 1920) // 2 * 2
        self.height = bounded_setting("CALL_VIDEO_HEIGHT", 720, 240, 1080) // 2 * 2
        self.fps = bounded_setting("CALL_VIDEO_FPS", 20, 5, 30)

    def status(self):
        ready = self.connection == "connected" and bool(self.sid) and monotonic() - self.latest < 2
        state = self.connection
        if state == "connected" and self.sid and not ready:
            state = "reconnecting"
        return {"participant_role": "station_camera", "connection_state": state,
                "video_ready": ready, "audio_ready": False,
                "video_track_sid": self.sid if ready else None}

    async def run(self):
        from livekit import rtc

        room = rtc.Room()
        source = None

        def state(value):
            self.connection = value
            self.changed()

        room.on("reconnecting", lambda: state("reconnecting"))
        room.on("reconnected", lambda: state("connected"))
        room.on("disconnected", lambda *_: state("disconnected"))
        try:
            while True:
                try:
                    grant = await self.grant()
                    break
                except LOSResponseError as exc:
                    if exc.status != 503:
                        raise
                    await asyncio.sleep(0.6)
            await room.connect(grant["url"], grant["token"],
                               rtc.RoomOptions(auto_subscribe=False, connect_timeout=8))
            state("connected")
            source = rtc.VideoSource(self.width, self.height)
            track = rtc.LocalVideoTrack.create_video_track("testbed-camera", source)
            options = rtc.TrackPublishOptions(
                source=rtc.TrackSource.SOURCE_CAMERA, simulcast=True,
                video_encoding=rtc.VideoEncoding(max_bitrate=1_500_000, max_framerate=self.fps),
            )
            publication = await room.local_participant.publish_track(track, options)
            self.sid = publication.sid
            sequence = -1
            while self.connection != "disconnected":
                started = monotonic()
                current = self.camera.latest_call_frame(sequence)
                if current and self.connection == "connected":
                    frame, sequence, stamp = current
                    pixels = await asyncio.to_thread(format_frame, frame, self.width, self.height)
                    if self.connection == "connected" and monotonic() - stamp < 2:
                        was_ready = self.status()["video_ready"]
                        source.capture_frame(rtc.VideoFrame(self.width, self.height, rtc.VideoBufferType.RGB24, pixels),
                                             timestamp_us=int(stamp * 1_000_000))
                        self.latest = stamp
                        if not was_ready:
                            self.changed()
                await asyncio.sleep(max(0, 1 / self.fps - (monotonic() - started)))
        finally:
            try:
                await room.disconnect()
            finally:
                if source is not None:
                    await source.aclose()
