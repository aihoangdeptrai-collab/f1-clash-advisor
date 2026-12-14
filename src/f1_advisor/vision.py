"""HUD region cropping, color/bar classification, and macOS Vision OCR."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .capture import crop_frame
from .state import (
    DriverObservation,
    OvertakeState,
    PaceMode,
    RaceObservation,
    TireCompound,
    WeatherCondition,
    weather_from_wetness,
)

OCRCallable = Callable[[np.ndarray], str]


class ROIConfig:
    """Normalized [x, y, w, h] region-of-interest definitions."""

    def __init__(self, rois: dict[str, list[float]], wear_is_remaining: bool = False) -> None:
        self.rois = rois
        self.wear_is_remaining = wear_is_remaining

    @classmethod
    def from_file(cls, path: str | Path) -> ROIConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data["rois"],
            wear_is_remaining=bool(data.get("wear_is_remaining", False)),
        )

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 2,
            "description": "Normalized [x, y, w, h] regions (0.0 to 1.0) relative to the mirrored iPhone game frame.",
            "wear_is_remaining": self.wear_is_remaining,
            "rois": self.rois,
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def crop(self, frame_bgr: np.ndarray, key: str) -> np.ndarray | None:
        if key not in self.rois:
            return None
        h, w = frame_bgr.shape[:2]
        nx, ny, nw, nh = self.rois[key]
        x1 = max(0, min(w - 1, int(round(nx * w))))
        y1 = max(0, min(h - 1, int(round(ny * h))))
        x2 = max(x1 + 1, min(w, int(round((nx + nw) * w))))
        y2 = max(y1 + 1, min(h, int(round((ny + nh) * h))))
        return frame_bgr[y1:y2, x1:x2]


class AppleVisionOCR:
    """Hardware-accelerated OCR using macOS Vision framework."""

    def __init__(self) -> None:
        try:
            import Quartz
            import Vision
        except ImportError as exc:
            raise RuntimeError(
                "pyobjc-framework-Vision and pyobjc-framework-Quartz are required for AppleVisionOCR."
            ) from exc
        self._Quartz = Quartz
        self._Vision = Vision

    def __call__(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0:
            return ""
        # Upscale small HUD crops so thin numerals read cleanly.
        h, w = crop_bgr.shape[:2]
        if h < 64:
            scale = max(2, int(np.ceil(64 / max(1, h))))
            crop_bgr = cv2.resize(
                crop_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC
            )

        ok, buf = cv2.imencode(".png", crop_bgr)
        if not ok:
            return ""
        data = buf.tobytes()

        Quartz = self._Quartz
        Vision = self._Vision

        ns_data = Quartz.CFDataCreate(None, data, len(data))
        provider = Quartz.CGDataProviderCreateWithCFData(ns_data)
        cg_image = Quartz.CGImageCreateWithPNGDataProvider(
            provider, None, True, Quartz.kCGRenderingIntentDefault
        )
        if cg_image is None:
            return ""

        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
        request.setUsesLanguageCorrection_(False)

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
            cg_image, None
        )
        success, _ = handler.performRequests_error_([request], None)
        if not success:
            return ""

        texts: list[str] = []
        for obs in request.results() or []:
            candidates = obs.topCandidates_(1)
            if candidates:
                texts.append(str(candidates[0].string()))
        return " ".join(texts).strip()


class TesseractOCR:
    """Optional CLI fallback using `tesseract` if installed via Homebrew."""

    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary or shutil.which("tesseract")
        if not self.binary:
            raise RuntimeError("tesseract binary not found in PATH.")

    def __call__(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0:
            return ""
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            cv2.imwrite(tmp.name, crop_bgr)
            proc = subprocess.run(
                [self.binary, tmp.name, "stdout", "--psm", "7"],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            return proc.stdout.strip()


class RapidOCREngine:
    """In-process ONNX OCR backend using rapidocr-onnxruntime."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR(use_cls=False, intra_op_num_threads=1, inter_op_num_threads=1,
                             det_limit_type="max", det_limit_side_len=640)

    def read_line(self, crop_bgr: np.ndarray) -> str:
        if not crop_bgr.size:
            return ""
        results, _ = self._ocr(crop_bgr, use_det=False, use_cls=False)
        if not results or len(results) != 1:
            return ""
        text, confidence = results[0]
        return str(text).strip() if confidence >= .90 else ""

    def __call__(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0:
            return ""
        h, w = crop_bgr.shape[:2]
        if h < 96:
            scale = max(2, min(4, int(np.ceil(96 / max(1, h)))))
            crop_bgr = cv2.resize(
                crop_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC
            )
        padded = cv2.copyMakeBorder(
            crop_bgr, 12, 12, 12, 12, cv2.BORDER_REPLICATE
        )
        res, _ = self._ocr(padded, use_cls=False)
        if not res:
            return ""
        return " ".join(str(item[1]) for item in res if len(item) >= 2).strip()


class DefaultOCR:
    """Use Apple Vision OCR on macOS, falling back to RapidOCR / Tesseract."""
    def __init__(self) -> None:
        self.vision_ocr = AppleVisionOCR()
        try:
            self.rapid_ocr = RapidOCREngine()
        except Exception:
            self.rapid_ocr = None
        tess_bin = shutil.which("tesseract")
        self.tess_ocr = TesseractOCR(tess_bin) if tess_bin else None
        self.vision_broken = False

    def read_line(self, crop_bgr: np.ndarray) -> str:
        if self.rapid_ocr is not None:
            return self.rapid_ocr.read_line(crop_bgr)
        return self(crop_bgr)

    def __call__(self, crop_bgr: np.ndarray) -> str:
        if not self.vision_broken:
            text = self.vision_ocr(crop_bgr)
            if text:
                return text
        if self.rapid_ocr is not None:
            text = self.rapid_ocr(crop_bgr)
            if text:
                # If Apple Vision returns empty on non-empty RapidOCR, skip Vision next time.
                self.vision_broken = True
                return text
        if self.tess_ocr is not None:
            return self.tess_ocr(crop_bgr)
        return ""


def build_default_ocr() -> OCRCallable:
    return DefaultOCR()


_LAP_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")
_INT_RE = re.compile(r"\b(\d{1,2})\b")
_PCT_RE = re.compile(r"(\d{1,3})\s*%?")
_STRICT_PCT_RE = re.compile(r"(\d{1,3})\s*%")


def parse_lap_text(text: str) -> tuple[int | None, int | None]:
    normalized = text.replace("l", "1").replace("I", "1").strip()
    match = _LAP_RE.search(normalized) or re.fullmatch(r"(\d{1,2})\s+(\d{1,2})", normalized)
    if not match:
        # On the portrait HUD, OCR can read the slash as a narrow "1".
        match = re.fullmatch(r"([1-9])1([2-9])", normalized)
    if not match:
        return None, None
    lap = int(match.group(1))
    total = int(match.group(2))
    if 1 <= lap <= total <= 30:
        return lap, total
    return None, None


def parse_position_text(text: str) -> int | None:
    cleaned = text.upper().replace("P", " ").strip()
    match = _INT_RE.search(cleaned)
    if not match:
        return None
    pos = int(match.group(1))
    return pos if 1 <= pos <= 30 else None


def parse_percentage_text(text: str) -> float | None:
    match = _PCT_RE.search(text)
    if not match:
        return None
    val = float(match.group(1))
    return val if 0.0 <= val <= 100.0 else None


def parse_driver_lap_text(text: str) -> int | None:
    """Parse per-driver lap badges like 'L4', 'LAP 4', '4/8', or '4'."""
    lap, _ = parse_lap_text(text)
    if lap is not None:
        return lap
    cleaned = text.upper().replace("LAP", " ").replace("L", " ").strip()
    match = _INT_RE.search(cleaned)
    if not match:
        return None
    val = int(match.group(1))
    return val if 1 <= val <= 30 else None


def classify_tire_compound(crop_bgr: np.ndarray, ocr_text: str = "") -> TireCompound:
    """Classify F1 Clash tire compound by letter badge or ring accent color."""
    upper = ocr_text.upper()
    if "S" in upper and "H" not in upper:
        return TireCompound.SOFT
    if "M" in upper:
        return TireCompound.MEDIUM
    if "H" in upper:
        return TireCompound.HARD
    if "I" in upper:
        return TireCompound.INTER
    if "W" in upper:
        return TireCompound.WET

    if crop_bgr.size == 0:
        return TireCompound.UNKNOWN

    # Trim outer border to reduce background bleed from driver portraits or track.
    ch, cw = crop_bgr.shape[:2]
    if ch >= 12 and cw >= 12:
        my, mx = max(1, ch // 6), max(1, cw // 6)
        crop_bgr = crop_bgr[my : ch - my, mx : cw - mx]

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    saturated = (s >= 100) & (v >= 80)
    total_px = float(crop_bgr.shape[0] * crop_bgr.shape[1])
    if total_px == 0:
        return TireCompound.UNKNOWN

    # OpenCV Hue is [0, 179].
    red_mask = (s >= 70) & (v >= 80) & ((h <= 15) | (h >= 160))
    yellow_mask = saturated & (h >= 18) & (h <= 35)
    green_mask = saturated & (h >= 40) & (h <= 85)
    blue_mask = saturated & (h >= 95) & (h <= 128)
    white_mask = (s <= 45) & (v >= 185)

    scores = {
        TireCompound.SOFT: int(np.count_nonzero(red_mask)),
        TireCompound.MEDIUM: int(np.count_nonzero(yellow_mask)),
        TireCompound.INTER: int(np.count_nonzero(green_mask)),
        TireCompound.WET: int(np.count_nonzero(blue_mask)),
        TireCompound.HARD: int(np.count_nonzero(white_mask)),
    }
    best_compound, best_count = max(scores.items(), key=lambda kv: kv[1])
    soft_ratio = scores[TireCompound.SOFT] / total_px
    other_best = max(c for k, c in scores.items() if k != TireCompound.SOFT) / total_px
    if soft_ratio >= 0.06 and soft_ratio >= 1.5 * other_best:
        return TireCompound.SOFT
    min_ratio = 0.12 if best_compound == TireCompound.HARD else 0.14
    if best_compound == TireCompound.SOFT or best_count / total_px < min_ratio:
        return TireCompound.UNKNOWN
    return best_compound


def classify_pace_mode(crop_bgr: np.ndarray, ocr_text: str = "") -> PaceMode:
    """Classify power-unit / pace mode from OCR text, 3-button vertical stack, or accent color."""
    upper = ocr_text.upper()
    if any(tok in upper for tok in ("FULL", "THROT", "BOOST", "PUSH", "FAST")):
        return PaceMode.BOOST
    if any(tok in upper for tok in ("CHARG", "CONS", "SAVE", "ECO", "SLOW")):
        return PaceMode.CONSERVE
    if any(tok in upper for tok in ("NORM", "BAL", "STD")):
        return PaceMode.NORMAL

    if crop_bgr.size == 0:
        return PaceMode.UNKNOWN

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # F1 Clash 2026 vertical 3-button stack: active button has bright white card background.
    ch, cw = crop_bgr.shape[:2]
    if ch > cw * 1.4:
        white_mask = (s <= 55) & (v >= 205)
        third = max(1, ch // 3)
        scores = {
            PaceMode.BOOST: float(np.mean(white_mask[:third, :])),
            PaceMode.NORMAL: float(np.mean(white_mask[third : 2 * third, :])),
            PaceMode.CONSERVE: float(np.mean(white_mask[2 * third :, :])),
        }
        best_mode, best_score = max(scores.items(), key=lambda kv: kv[1])
        if best_score >= 0.25:
            return best_mode

    sat = (s >= 95) & (v >= 80)
    total_px = max(1.0, float(ch * cw))

    red_orange = np.count_nonzero(sat & ((h <= 15) | (h >= 165))) / total_px
    blue_cyan = np.count_nonzero(sat & (h >= 88) & (h <= 130)) / total_px
    green_yellow = np.count_nonzero(sat & (h >= 18) & (h <= 80)) / total_px

    if red_orange > 0.08 and red_orange > blue_cyan:
        return PaceMode.BOOST
    if blue_cyan > 0.08 and blue_cyan > red_orange:
        return PaceMode.CONSERVE
    if green_yellow > 0.08:
        return PaceMode.NORMAL
    return PaceMode.UNKNOWN


def classify_overtake_state(crop_bgr: np.ndarray, ocr_text: str = "") -> OvertakeState:
    """Classify Overtake Mode state (READY / ACTIVE / UNAVAILABLE) from text or yellow READY bar."""
    upper = ocr_text.upper()
    if "ACTIVE" in upper:
        return OvertakeState.ACTIVE
    if "READY" in upper or "OVERTAKE" in upper:
        return OvertakeState.READY

    if crop_bgr.size == 0:
        return OvertakeState.UNKNOWN

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total_px = max(1.0, float(crop_bgr.shape[0] * crop_bgr.shape[1]))

    # F1 Clash 2026: READY is a bright yellow banner; ACTIVE glows cyan/magenta.
    yellow_ready = np.count_nonzero((s >= 120) & (v >= 180) & (h >= 18) & (h <= 38)) / total_px
    active_glow = np.count_nonzero((s >= 110) & (v >= 170) & (h >= 130) & (h <= 165)) / total_px
    if active_glow > 0.15:
        return OvertakeState.ACTIVE
    if yellow_ready > 0.30:
        return OvertakeState.READY
    return OvertakeState.UNAVAILABLE


def classify_pit_queued(crop_bgr: np.ndarray, ocr_text: str = "") -> bool | None:
    """Detect whether 'Cancel Pit Stop' (red) is active vs yellow 'Pit Stop'."""
    upper = ocr_text.upper()
    if "CANCEL" in upper:
        return True
    if "PIT STOP" in upper:
        return False
    if crop_bgr.size == 0:
        return None

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total_px = max(1.0, float(crop_bgr.shape[0] * crop_bgr.shape[1]))

    red_ratio = np.count_nonzero((s >= 110) & (v >= 130) & ((h <= 12) | (h >= 165))) / total_px
    yellow_ratio = np.count_nonzero((s >= 110) & (v >= 160) & (h >= 18) & (h <= 38)) / total_px
    if red_ratio > 0.25 and red_ratio > yellow_ratio:
        return True
    if yellow_ratio > 0.25:
        return False
    return None


def estimate_vertical_bar_fill_pct(crop_bgr: np.ndarray) -> float | None:
    """Estimate vertical battery bar fill % from bottom up."""
    if crop_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Cyan/bright battery fill sits inside dark track.
    active = (hsv[:, :, 2] >= 150) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 0] >= 75) & (hsv[:, :, 0] <= 115)
    row_active = active.mean(axis=1) > 0.25
    if not np.any(row_active):
        return 0.0
    topmost = int(np.min(np.where(row_active)[0]))
    h = crop_bgr.shape[0]
    pct = 100.0 * (h - topmost) / max(1, h)
    return round(min(100.0, max(0.0, pct)), 1)


def estimate_bar_fill_pct(crop_bgr: np.ndarray) -> float | None:
    """Estimate horizontal progress bar fill percentage from center rows (ignoring thin borders)."""
    if crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    y1, y2 = (h // 4, max(h // 4 + 1, 3 * h // 4)) if h >= 6 else (0, h)
    # Trim 1px left/right border when wide enough so outline borders don't inflate fill %.
    x1, x2 = (1, w - 1) if w >= 12 else (0, w)
    inner = crop_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    active = (hsv[:, :, 2] >= 165) | ((hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 120))
    col_active = active.mean(axis=0) > 0.35
    if not np.any(col_active):
        return 0.0
    pct = 100.0 * float(np.mean(col_active))
    return round(min(100.0, max(0.0, pct)), 1)


def classify_weather(crop_bgr: np.ndarray, ocr_text: str) -> tuple[WeatherCondition, float | None]:
    strict_match = _STRICT_PCT_RE.search(ocr_text)
    wetness = float(strict_match.group(1)) if strict_match else None
    if wetness is not None and not (0.0 <= wetness <= 100.0):
        wetness = None
    if wetness is not None:
        return weather_from_wetness(wetness), wetness
    upper = ocr_text.upper()

    if "HEAVY" in upper or "STORM" in upper:
        return WeatherCondition.HEAVY_RAIN, wetness
    if "RAIN" in upper or "WET" in upper:
        return WeatherCondition.RAIN, wetness
    if "DAMP" in upper or "DRIZZLE" in upper:
        return WeatherCondition.DAMP, wetness
    if any(tok in upper for tok in ("DRY", "SUN", "CLEAR", "CLOUD", "OVERCAST")):
        if wetness is None or wetness < 5.0:
            return WeatherCondition.DRY, wetness

    # Fall back to blue raindrop icon presence.
    if crop_bgr.size > 0:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        blue_ratio = np.count_nonzero(
            (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 80)
        ) / max(1.0, float(crop_bgr.shape[0] * crop_bgr.shape[1]))
        if blue_ratio > 0.10:
            return WeatherCondition.RAIN, None

    return WeatherCondition.UNKNOWN, None


def classify_next_weather_icon(crop_bgr: np.ndarray) -> tuple[bool | None, float]:
    """Rain forecast from the NEXT-condition icon: blue raindrops -> True, white cloud only -> False."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    total = max(1.0, float(hsv.shape[0] * hsv.shape[1]))
    blue = np.count_nonzero(
        (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 80)
    ) / total
    white = np.count_nonzero((hsv[:, :, 1] < 60) & (hsv[:, :, 2] >= 170)) / total
    if blue > 0.06:
        return True, round(blue, 4)
    if blue < 0.02 and white > 0.05:
        return False, round(blue, 4)
    return None, round(blue, 4)


class HUDReader:
    """Extracts a RaceObservation from a mirrored F1 Clash frame."""

    def __init__(self, roi_config: ROIConfig, ocr_fn: OCRCallable | None = None,
                 *, reuse_unchanged: bool = False) -> None:
        self.roi_config = roi_config
        self.ocr_fn = ocr_fn if ocr_fn is not None else build_default_ocr()
        self._ocr_cache: dict[str, tuple[np.ndarray, str]] | None = {} if reuse_unchanged else None

    def _text(self, key: str, crop: np.ndarray) -> str:
        read = self.ocr_fn
        if self._ocr_cache is not None and key.startswith(("d1_", "d2_")) and key.endswith(
            ("_pos", "_lap", "_wear", "_fuel", "_fuel_text", "_pit")
        ):
            read = getattr(self.ocr_fn, "read_line", read)
        cache = self._ocr_cache
        if cache is None:
            return read(crop)
        previous = cache.get(key)
        if previous is not None and np.array_equal(previous[0], crop):
            return previous[1]
        text = read(crop)
        cache[key] = (crop.copy(), text)
        return text

    def read_frame(self, frame_bgr: np.ndarray, *, require_race_lap: bool = False) -> RaceObservation:
        obs = RaceObservation()

        lap_crop = self.roi_config.crop(frame_bgr, "lap")
        if lap_crop is not None:
            obs.lap, obs.total_laps = parse_lap_text(self._text("lap", lap_crop))
            if obs.lap is None and lap_crop.shape[0] >= 40:
                # Retina capture can blur the slash at the OCR engine's working scale.
                smaller = cv2.resize(lap_crop, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                obs.lap, obs.total_laps = parse_lap_text(self._text("lap_half", smaller))
            if obs.lap is None and frame_bgr.shape[0] > frame_bgr.shape[1]:
                header = crop_frame(frame_bgr, (.422, .05, .157, .054))
                obs.lap, obs.total_laps = parse_lap_text(self._text("lap_header", header))
        if require_race_lap and obs.lap is None:
            return obs

        weather_crop = self.roi_config.crop(frame_bgr, "weather")
        if weather_crop is not None:
            weather_text = self._text("weather", weather_crop)
            obs.weather, obs.wetness_pct = classify_weather(weather_crop, weather_text)
            temperature = re.search(r"(?<![\d.])(-?\d{1,2})\s*(?:°\s*°?\s*C|°?\s*℃)", weather_text, re.IGNORECASE)
            if temperature and -15 <= int(temperature[1]) <= 65:
                obs.temperature_c = float(temperature[1])
            if re.search(r"\b(?:RAIN(?:ING)?|DRIZZLE|STORM)\b", weather_text, re.IGNORECASE):
                obs.rain_reported = True
            elif re.search(r"\b(?:SUNNY|CLEAR|CLOUDY|OVERCAST)\b", weather_text, re.IGNORECASE):
                obs.rain_reported = False

        countdown_crop = self.roi_config.crop(frame_bgr, "weather_countdown")
        if countdown_crop is not None:
            countdown = re.fullmatch(r"\s*(\d{1,2})\s*:\s*([0-5]\d)\s*",
                                     self._text("weather_countdown", countdown_crop))
            if countdown:
                minutes, seconds = map(int, countdown.groups())
                obs.weather_countdown_s = minutes * 60 + seconds

        next_crop = self.roi_config.crop(frame_bgr, "weather_next")
        if next_crop is not None and next_crop.size > 0:
            obs.next_weather_rain, obs.next_icon_blue_ratio = classify_next_weather_icon(next_crop)

        sc_crop = self.roi_config.crop(frame_bgr, "safety_car")
        if sc_crop is not None:
            sc_text = self._text("safety_car", sc_crop).upper()
            obs.safety_car = "SAFETY" in sc_text or "VSC" in sc_text

        obs.driver1 = self._read_driver(frame_bgr, "d1")
        obs.driver2 = self._read_driver(frame_bgr, "d2")
        return obs

    def _read_driver(self, frame_bgr: np.ndarray, prefix: str) -> DriverObservation:
        drv = DriverObservation()

        pos_crop = self.roi_config.crop(frame_bgr, f"{prefix}_pos")
        if pos_crop is not None:
            drv.position = parse_position_text(self._text(f"{prefix}_pos", pos_crop))
            if drv.position is None and self._ocr_cache is not None and hasattr(self.ocr_fn, "read_line"):
                drv.position = parse_position_text(self._text(f"{prefix}_position_retry", pos_crop))
            if drv.position is None:
                gray = cv2.cvtColor(pos_crop, cv2.COLOR_BGR2GRAY)
                if gray.mean() < 128:
                    gray = cv2.bitwise_not(gray)
                _, contrast = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                contrast = cv2.copyMakeBorder(contrast, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
                bgr = cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)
                drv.position = parse_position_text(self._text(f"{prefix}_position_contrast", bgr))

        lap_crop = self.roi_config.crop(frame_bgr, f"{prefix}_lap")
        if lap_crop is not None:
            drv.lap = parse_driver_lap_text(self._text(f"{prefix}_lap", lap_crop))
        if drv.position is None and drv.lap is None and pos_crop is not None and lap_crop is not None:
            return drv

        tire_crop = self.roi_config.crop(frame_bgr, f"{prefix}_tire")
        if tire_crop is not None:
            drv.tire = classify_tire_compound(tire_crop, self._text(f"{prefix}_tire", tire_crop))

        wear_val: float | None = None
        wear_crop = self.roi_config.crop(frame_bgr, f"{prefix}_wear")
        if wear_crop is not None:
            cond = parse_percentage_text(self._text(f"{prefix}_wear", wear_crop))
            if cond is not None:
                wear_val = round(100.0 - cond, 1) if self.roi_config.wear_is_remaining else cond

        if wear_val is None:
            bar_crop = self.roi_config.crop(frame_bgr, f"{prefix}_tire_bar")
            if bar_crop is not None:
                bar = estimate_bar_fill_pct(bar_crop)
                if bar is not None:
                    wear_val = round(100.0 - bar, 1)
                    drv.wear_from_bar = True
        drv.wear_pct = wear_val

        fuel_val: float | None = None
        label_crop = self.roi_config.crop(frame_bgr, f"{prefix}_fuel_text")
        if label_crop is not None:
            fuel_val = parse_percentage_text(self._text(f"{prefix}_fuel_text", label_crop))
            if fuel_val is None:
                fuel_val = parse_percentage_text(self._text(f"{prefix}_fuel_label_retry", label_crop))
        fuel_crop = self.roi_config.crop(frame_bgr, f"{prefix}_fuel")
        if fuel_val is None and fuel_crop is not None:
            fuel_val = parse_percentage_text(self._text(f"{prefix}_fuel", fuel_crop))
            if fuel_val is None and f"{prefix}_fuel_bar" not in self.roi_config.rois:
                fuel_val = estimate_bar_fill_pct(fuel_crop)
        if fuel_val is None:
            fuel_bar_crop = self.roi_config.crop(frame_bgr, f"{prefix}_fuel_bar")
            if fuel_bar_crop is not None:
                fuel_val = estimate_vertical_bar_fill_pct(fuel_bar_crop)
        drv.fuel_pct = fuel_val

        mode_crop = self.roi_config.crop(frame_bgr, f"{prefix}_mode")
        if mode_crop is not None:
            mode = classify_pace_mode(mode_crop)
            if mode == PaceMode.UNKNOWN:
                mode = classify_pace_mode(mode_crop, self._text(f"{prefix}_mode", mode_crop))
            drv.mode = mode

        pit_crop = self.roi_config.crop(frame_bgr, f"{prefix}_pit")
        if pit_crop is not None:
            pit_q = classify_pit_queued(pit_crop)
            if pit_q is None:
                pit_q = classify_pit_queued(pit_crop, self._text(f"{prefix}_pit", pit_crop))
            drv.pit_queued = pit_q

        ovt_crop = self.roi_config.crop(frame_bgr, f"{prefix}_overtake")
        if ovt_crop is not None:
            ovt = classify_overtake_state(ovt_crop)
            if ovt == OvertakeState.UNKNOWN:
                ovt = classify_overtake_state(ovt_crop, self._text(f"{prefix}_overtake", ovt_crop))
            drv.overtake = ovt

        return drv
