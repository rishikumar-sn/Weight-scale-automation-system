"""Bitrate-controlled AV1 WebM compression and legacy AVI playback."""
from __future__ import annotations

import math
import shutil
import os
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg

MAX_VIDEO_BYTES = 200_000
LEGACY_VIDEO_BYTES = 500_000
TARGET_BYTES = 185_000


def compressed_path(raw: Path) -> Path:
    return raw.with_name("video.webm")


def temporary_path(raw: Path) -> Path:
    return raw.with_name(".video.compressed.webm")


def passlog_path(raw: Path) -> Path:
    return raw.with_name(".video-av1-pass")


def clear_passlogs(raw: Path) -> None:
    for path in raw.parent.glob(f"{passlog_path(raw).name}*"):
        path.unlink(missing_ok=True)


def _ffmpeg(args):
    return subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def encode_video(source: Path, output: Path) -> None:
    """Use AV1 two-pass VBR, adapting resolution/fps to the available bitrate."""
    reader = cv2.VideoCapture(str(source))
    try:
        width, height, frames = (int(reader.get(prop)) for prop in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
        fps = reader.get(cv2.CAP_PROP_FPS)
    finally:
        reader.release()
    if min(width, height, frames) <= 0 or not math.isfinite(fps) or fps <= 0:
        raise RuntimeError("The source recording is empty or unreadable")
    duration = frames / fps
    bitrate = max(500, int(TARGET_BYTES * 8 / duration))
    source_edge = max(width, height)
    aspect = source_edge / min(width, height)
    # Allocate enough bits per pixel to preserve usable details at the target
    # rate. Prefer temporal continuity for hand motion, lowering FPS only for
    # very long clips which otherwise would have insufficient spatial detail.
    target_fps = min(fps, 10.0)
    if bitrate < 35_000:
        target_fps = min(target_fps, 6.0)
    if bitrate < 12_000:
        target_fps = min(target_fps, 3.0)
    edge = min(source_edge, 1280, max(96, math.sqrt(bitrate * aspect / (target_fps * .035))))
    passlog = passlog_path(source)
    try:
        for _ in range(10):
            size = [max(2, round(side * edge / source_edge / 2) * 2) for side in (width, height)]
            if frames == 1:
                target_fps = fps
            filters = f"scale={size[0]}:{size[1]}:flags=lanczos,fps={target_fps:.8g}"
            args = [
                "-y", "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", filters, "-c:v", "libaom-av1", "-cpu-used", "7",
                "-row-mt", "1", "-threads", "2", "-pix_fmt", "yuv420p",
                "-g", str(max(12, round(target_fps * 10))), "-b:v", str(bitrate),
                "-passlogfile", str(passlog),
            ]
            _ffmpeg([*args, "-pass", "1", "-f", "null", os.devnull])
            _ffmpeg([*args, "-pass", "2", "-f", "webm", str(output)])
            actual = output.stat().st_size
            if actual < MAX_VIDEO_BYTES:
                _verify(output, duration, target_fps)
                return
            # Two-pass bitrate has small container/encoder overhead. Tighten the
            # next target and reduce dimensions before dropping more frames.
            bitrate = max(200, int(bitrate * min(.85, TARGET_BYTES / actual)))
            if edge > 96:
                edge = max(96, edge * .85)
            elif target_fps > 1 and frames > 1:
                target_fps = max(1, target_fps * .75)
        raise RuntimeError("Could not fit the clip under 200 KB")
    finally:
        clear_passlogs(source)


def merge_workspace(output: Path) -> Path:
    return output.with_name(f".{output.stem}.merge")


def merge_videos(sources: list[Path], output: Path) -> None:
    """Concatenate the captured clips in order and encode one bounded AV1 video."""
    if not sources:
        raise ValueError("No recordings were supplied for the loan video")
    if len(sources) == 1 and sources[0].suffix == ".webm" and sources[0].stat().st_size < MAX_VIDEO_BYTES:
        shutil.copyfile(sources[0], output)
        return
    workspace = merge_workspace(output)
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        # Normalise the clips losslessly before concatenating. Individual AV1
        # encodes may have different frame sizes, aspect ratios and frame rates.
        sizes = []
        rates = []
        for source in sources:
            reader = cv2.VideoCapture(str(source))
            try:
                width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = reader.get(cv2.CAP_PROP_FPS)
            finally:
                reader.release()
            if min(width, height) <= 0 or not math.isfinite(fps) or fps <= 0:
                raise RuntimeError(f"Unreadable capture video: {source.name}")
            sizes.append((width, height))
            rates.append(fps)
        # Keep the camera orientation of the first clip. Pad a clip if settings
        # changed mid-loan rather than distorting or cropping its contents.
        width, height = sizes[0]
        edge = min(1280, max(max(size) for size in sizes))
        ratio = edge / max(width, height)
        width, height = max(2, round(width * ratio / 2) * 2), max(2, round(height * ratio / 2) * 2)
        fps = min(10.0, max(rates))
        filters = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps:.8g}")
        lines = []
        for index, source in enumerate(sources):
            clip = workspace / f"clip-{index:04d}.mkv"
            _ffmpeg(["-y", "-i", str(source), "-map", "0:v:0", "-an", "-vf", filters,
                     "-c:v", "ffv1", "-threads", "2", str(clip)])
            lines.append(f"file '{clip.name}'")
        concat = workspace / "clips.txt"
        concat.write_text("\n".join(lines) + "\n", encoding="ascii")
        combined = workspace / "combined.mkv"
        _ffmpeg(["-y", "-f", "concat", "-safe", "1", "-i", str(concat), "-map", "0:v:0",
                 "-c", "copy", str(combined)])
        encode_video(combined, output)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def _verify(path: Path, expected_duration: float, fps: float) -> None:
    result = _ffmpeg(["-xerror", "-i", str(path), "-map", "0:v:0",
                      "-progress", "pipe:1", "-f", "null", os.devnull])
    values = dict(line.split("=", 1) for line in result.stdout.decode().splitlines() if "=" in line)
    frames = int(values.get("frame", 0))
    duration = int(values.get("out_time_us", 0)) / 1_000_000
    if frames < 1 or abs(duration - expected_duration) > max(.15, 1 / fps + .05):
        raise RuntimeError("The compressed video could not be decoded for the recorded duration")


def playback_webm(path: Path):
    """Fallback MJPEG playback for browsers without native AV1 decoding."""
    process = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
         "-re", "-i", str(path), "-an", "-c:v", "mjpeg", "-threads", "1",
         "-q:v", "5", "-f", "mpjpeg", "-boundary_tag", "frame", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        while chunk := process.stdout.read(8192):
            yield chunk
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def playback_frames(reader):
    """Read the stored AVI at its recorded frame rate for browser playback."""
    try:
        interval = 1 / (reader.get(cv2.CAP_PROP_FPS) or 10)
        start = time.monotonic()
        index = 0
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            edge = max(frame.shape[:2])
            if edge > 960:
                frame = cv2.resize(frame, None, fx=960 / edge, fy=960 / edge, interpolation=cv2.INTER_AREA)
            ok, image = cv2.imencode(".jpg", frame)
            if not ok:
                break
            time.sleep(max(0, start + index * interval - time.monotonic()))
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image.tobytes() + b"\r\n"
            index += 1
        yield b"--frame--\r\n"
    finally:
        reader.release()
