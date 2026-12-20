"""Encode and independently decode-check the rendered evaluation frames."""

import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

from .rendering import SIZE


class Video:
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.frames = 0
        self.ffmpeg = shutil.which("ffmpeg")
        if self.ffmpeg:
            command = [
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                "-r", str(fps), "-i", "-", "-an", "-threads", "2", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path),
            ]
            self.writer = subprocess.Popen(command, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE,
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"OpenCV could not create {path}")

    def append(self, image):
        if self.ffmpeg:
            self.writer.stdin.write(image.tobytes())
        else:
            self.writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        self.frames += 1

    def __enter__(self):
        return self

    def __exit__(self, error_type, *_):
        if self.ffmpeg:
            try:
                self.writer.stdin.close()
            except BrokenPipeError:
                pass
            code = self.writer.wait()
            if code and error_type is None:
                raise RuntimeError(f"FFmpeg failed for {self.path} with exit status {code}")
        else:
            self.writer.release()

    def verify(self, preview_frame=None):
        frames = 0
        preview = None
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - self.fps) > 0.001:
                raise RuntimeError(f"Invalid video or frame rate: {self.path}")
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                if bgr.shape[:2] != SIZE[::-1]:
                    raise RuntimeError(f"Unexpected frame size: {self.path}")
                if frames == preview_frame:
                    preview = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                frames += 1
        finally:
            capture.release()
        if frames != self.frames:
            raise RuntimeError(f"{self.path}: decoded {frames} of {self.frames} frames")
        return preview
