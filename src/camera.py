# -*- coding: utf-8 -*-
"""Camera helpers for OpenCV capture on desktop systems."""

from __future__ import annotations

import re
import time
from pathlib import Path

import cv2


BACKENDS = {
    "auto": None,
    "any": cv2.CAP_ANY,
    "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
}


def open_camera(index, width, height, fps, backend="auto", fourcc="MJPG"):
    """Open a camera with settings that work better for USB webcams on Linux."""
    backend_id = BACKENDS.get(backend)
    if backend_id is None:
        backend_id = getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)

    cap = cv2.VideoCapture(index, backend_id)
    if not cap.isOpened() and backend != "any":
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_ANY)

    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


def read_frame_with_retry(cap, attempts=45, delay=0.05):
    """Read a frame, allowing time for the camera stream to warm up."""
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None:
            return True, frame
        time.sleep(delay)
    return False, None


def list_camera_candidates(max_index, width, height, fps, backend="auto", fourcc="MJPG"):
    """Probe camera indexes and report whether each one returns a frame."""
    names = v4l2_device_names()
    rows = []
    for index in range(max_index + 1):
        cap = open_camera(index, width, height, fps, backend=backend, fourcc=fourcc)
        opened = cap.isOpened()
        frame_ok = False
        shape = ""
        if opened:
            frame_ok, frame = read_frame_with_retry(cap, attempts=10, delay=0.03)
            if frame_ok:
                shape = f"{frame.shape[1]}x{frame.shape[0]}"
        cap.release()
        rows.append(
            {
                "index": index,
                "name": names.get(index, ""),
                "opened": opened,
                "frame_ok": frame_ok,
                "shape": shape,
            }
        )
    return rows


def print_camera_candidates(rows):
    print("[INFO] Câmeras detectadas/testadas:")
    for row in rows:
        status = "ok" if row["frame_ok"] else "sem frame"
        opened = "abriu" if row["opened"] else "não abriu"
        name = f" - {row['name']}" if row["name"] else ""
        shape = f" - {row['shape']}" if row["shape"] else ""
        print(f"  {row['index']}: {opened}, {status}{shape}{name}")


def v4l2_device_names():
    names = {}
    for path in Path("/sys/class/video4linux").glob("video*/name"):
        match = re.search(r"video(\d+)", str(path))
        if not match:
            continue
        try:
            names[int(match.group(1))] = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
    return names
