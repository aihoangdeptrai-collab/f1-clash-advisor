"""Screen, window, image, and video capture sources for macOS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class WindowBounds:
    """Bounding box for a macOS window in screen coordinates."""

    x: int
    y: int
    width: int
    height: int
    owner: str
    title: str
    window_id: int = 0


def list_windows(filter_text: str | None = None) -> list[WindowBounds]:
    """Return visible on-screen macOS windows, optionally filtered by owner or title."""
    try:
        import Quartz
    except ImportError as exc:
        raise RuntimeError(
            "pyobjc-framework-Quartz is required for macOS window discovery."
        ) from exc

    options = (
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements
    )
    raw_windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
    results: list[WindowBounds] = []
    needle = filter_text.lower() if filter_text else None

    for win in raw_windows or []:
        layer = int(win.get("kCGWindowLayer", 0))
        if layer != 0:
            continue
        bounds = win.get("kCGWindowBounds") or {}
        width = int(bounds.get("Width", 0))
        height = int(bounds.get("Height", 0))
        if width < 100 or height < 100:
            continue

        owner = str(win.get("kCGWindowOwnerName", "") or "")
        title = str(win.get("kCGWindowName", "") or "")
        if needle and needle not in owner.lower() and needle not in title.lower():
            continue

        results.append(
            WindowBounds(
                x=int(bounds.get("X", 0)),
                y=int(bounds.get("Y", 0)),
                width=width,
                height=height,
                owner=owner,
                title=title,
                window_id=int(win.get("kCGWindowNumber", 0)),
            )
        )
    return results


def find_window(query: str) -> WindowBounds:
    """Find the best matching visible window, prioritizing owner name over title matches."""
    matches = list_windows(query)
    needle = query.lower()
    if needle in {"quicktime player", "iphone mirroring", "movie recording"}:
        owner = "quicktime player" if needle == "movie recording" else needle
        matches = [w for w in matches if w.owner.lower() == owner]
        if owner == "quicktime player":
            matches = [w for w in matches if "movie recording" in w.title.lower()]
    if not matches:
        available = [f"{w.owner}: {w.title!r}" for w in list_windows()]
        raise LookupError(
            f"No visible window matched {query!r}. Visible windows: {available}"
        )
    return max(
        matches,
        key=lambda w: (
            w.owner.lower() == needle,
            needle in w.owner.lower(),
            w.width * w.height,
        ),
    )


def _capture_window_quartz(window_id: int) -> np.ndarray | None:
    """Capture a specific macOS window by CGWindowID (works even if partially covered)."""
    import Quartz

    cg_img = Quartz.CGWindowListCreateImage(
        Quartz.CGRectNull,
        Quartz.kCGWindowListOptionIncludingWindow,
        window_id,
        Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution,
    )
    if cg_img is None:
        return None
    w = Quartz.CGImageGetWidth(cg_img)
    h = Quartz.CGImageGetHeight(cg_img)
    bpr = Quartz.CGImageGetBytesPerRow(cg_img)
    if w <= 0 or h <= 0:
        return None
    provider = Quartz.CGImageGetDataProvider(cg_img)
    cf_data = Quartz.CGDataProviderCopyData(provider)
    buf = np.frombuffer(cf_data, dtype=np.uint8)
    arr = buf.reshape((h, bpr // 4, 4))[:, :w, :3]
    return arr.copy()


class WindowCaptureSource:
    """Live screen capture targeting a macOS window (e.g., QuickTime Player or iPhone Mirroring)."""

    def __init__(self, window_query: str, title_bar_trim_px: int = 28, crop_norm=None) -> None:
        self.window_query = window_query
        self.title_bar_trim_px = title_bar_trim_px
        self.crop_norm = crop_norm
        self._sct = None
        self._checked_permission = False
        self._requested_permission = False
        self._window_capture_dir = None

    def _grab_quicktime(self, bounds: WindowBounds) -> np.ndarray:
        if self._window_capture_dir is None:
            self._window_capture_dir = TemporaryDirectory(prefix="f1-advisor-preview-")
        path = Path(self._window_capture_dir.name) / "preview.jpg"
        path.unlink(missing_ok=True)
        result = run(
            ["/usr/sbin/screencapture", "-x", "-o", f"-l{bounds.window_id}", "-t", "jpg", str(path)],
            capture_output=True, text=True, timeout=4,
        )
        if result.returncode or not path.is_file():
            raise RuntimeError(result.stderr.strip() or "Could not capture the QuickTime preview window.")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Could not decode the QuickTime preview.")
        # Window-only QuickTime capture already contains the full portrait preview.
        return crop_frame(frame, self.crop_norm)

    def _ensure_permission(self) -> None:
        if self._checked_permission:
            return
        import Quartz

        if not Quartz.CGPreflightScreenCaptureAccess():
            if not self._requested_permission:
                self._requested_permission = True
                Quartz.CGRequestScreenCaptureAccess()
            raise PermissionError(
                "Allow screen recording for the advisor or the app that launched it in "
                "System Settings → Privacy & Security, then quit and reopen the advisor."
            )
        self._checked_permission = True

    def _ensure_sct(self):
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        return self._sct

    def grab(self) -> np.ndarray:
        """Capture the current window frame as a BGR numpy array."""
        try:
            bounds = find_window(self.window_query)
        except LookupError:
            self._ensure_permission()
            bounds = find_window(self.window_query)
        if bounds.owner == "QuickTime Player" and bounds.window_id:
            return self._grab_quicktime(bounds)
        self._ensure_permission()
        if bounds.window_id:
            frame = _capture_window_quartz(bounds.window_id)
            if frame is not None and frame.shape[0] > 50:
                trim = min(round(self.title_bar_trim_px * frame.shape[0] / bounds.height),
                           max(0, frame.shape[0] - 50))
                return crop_frame(frame[trim:], self.crop_norm)

        trim = min(self.title_bar_trim_px, max(0, bounds.height - 50))
        monitor = {
            "left": bounds.x,
            "top": bounds.y + trim,
            "width": bounds.width,
            "height": bounds.height - trim,
        }
        sct = self._ensure_sct()
        shot = sct.grab(monitor)
        # mss returns BGRA; drop alpha channel to match OpenCV BGR convention.
        return crop_frame(np.asarray(shot, dtype=np.uint8)[:, :, :3], self.crop_norm)

    def close(self) -> None:
        if self._window_capture_dir is not None:
            self._window_capture_dir.cleanup()
            self._window_capture_dir = None
        if self._sct is not None:
            self._sct.close()
            self._sct = None


class RegionCaptureSource:
    """Live screen capture targeting a fixed [x, y, width, height] region."""

    def __init__(self, x: int, y: int, width: int, height: int) -> None:
        self.monitor = {"left": x, "top": y, "width": width, "height": height}
        self._sct = None

    def grab(self) -> np.ndarray:
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        shot = self._sct.grab(self.monitor)
        return np.asarray(shot, dtype=np.uint8)[:, :, :3].copy()

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


def crop_frame(frame: np.ndarray, crop_norm) -> np.ndarray:
    if crop_norm is None:
        return frame
    nx, ny, nw, nh = crop_norm
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, round(nx * w)))
    y1 = max(0, min(h - 1, round(ny * h)))
    x2 = max(x1 + 1, min(w, round((nx + nw) * w)))
    y2 = max(y1 + 1, min(h, round((ny + nh) * h)))
    return frame[y1:y2, x1:x2]


class FileCaptureSource:
    """Offline frame source from an image or recorded race video."""

    def __init__(
        self,
        path: str | Path,
        sample_fps: float = 2.0,
        crop_norm: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Capture source not found: {self.path}")
        self.sample_fps = sample_fps
        self.crop_norm = crop_norm
        self._is_image = self.path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        self._cap: cv2.VideoCapture | None = None
        self._step = 1

        if not self._is_image:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.path}")
            native_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._step = max(1, int(round(native_fps / max(0.1, sample_fps))))

    def _apply_crop(self, frame: np.ndarray) -> np.ndarray:
        return crop_frame(frame, self.crop_norm)

    def frames(self) -> Iterator[np.ndarray]:
        """Yield BGR frames from the image or sampled video."""
        if self._is_image:
            img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read image: {self.path}")
            yield self._apply_crop(img)
            return

        assert self._cap is not None
        idx = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            if idx % self._step == 0:
                yield self._apply_crop(frame)
            idx += 1

    def grab(self) -> np.ndarray:
        """Grab a single frame (the image itself, or the next sampled video frame)."""
        if self._is_image:
            img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read image: {self.path}")
            return self._apply_crop(img)

        assert self._cap is not None
        for _ in range(self._step):
            ok, frame = self._cap.read()
            if not ok:
                raise EOFError(f"End of video reached: {self.path}")
        return self._apply_crop(frame)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
