"""Always-on-top tkinter HUD overlay and headless console renderer."""

from __future__ import annotations

import ctypes
import os
import sys
import tkinter as tk
from tkinter import font as tkfont
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from typing import Callable

from .pre_race import PairedRacePlan
from .state import DriverState, OvertakeState, PaceMode, RaceState, TireCompound
from .strategy import DriverAdvice, RaceAdvice, TrackProfile

BG, PANEL, BOXBG, EDGE = "#000000", "#0C0E14", "#1A1D24", "#22252C"
TX, DIM, FAINT, TRACK = "#F2F4F8", "#9C9FA6", "#5E616A", "#2A2D35"
RED, TEAM, GOLD, WET_BLUE, GREEN, YELLOW, AMBER, ORANGE = (
    "#E10600", "#FF8000", "#FFB020", "#38A0FF", "#34D399", "#FFD500", "#FFB020", "#FF8A00")
S_RED = "#FF3B30"
COMPOUND_COLORS = {TireCompound.SOFT: S_RED, TireCompound.MEDIUM: YELLOW, TireCompound.HARD: TX,
                   TireCompound.INTER: GREEN, TireCompound.WET: WET_BLUE, TireCompound.UNKNOWN: DIM}
COMPOUND_LETTERS = {TireCompound.SOFT: "S", TireCompound.MEDIUM: "M", TireCompound.HARD: "H",
                    TireCompound.INTER: "I", TireCompound.WET: "W", TireCompound.UNKNOWN: "?"}
SIDE_TITLES = ("LEFT", "RIGHT")
FILLER_REASON = "Waiting for the current tire change"
WIDTH, HEAD_H, CARD_H, RADIO_H = 352, 84, 300, 78
TOP_H, HERO_H, BODY_H = 32, 60, 136


def _wear_color(life: float) -> str:
    return GREEN if life >= 60 else YELLOW if life >= 35 else ORANGE if life >= 20 else S_RED


def _mix(a: str, b: str, t: float) -> str:
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(ca, cb))


def _fmt_countdown(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    minutes, secs = divmod(max(0, int(seconds)), 60)
    return f"{minutes}:{secs:02d}"


def _register_overlay_fonts(directory: Path) -> None:
    if sys.platform != "darwin":
        return
    frameworks = "/System/Library/Frameworks"
    cf = ctypes.CDLL(f"{frameworks}/CoreFoundation.framework/CoreFoundation")
    ct = ctypes.CDLL(f"{frameworks}/CoreText.framework/CoreText")
    create_url = cf.CFURLCreateFromFileSystemRepresentation
    create_url.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
    create_url.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None
    register = ct.CTFontManagerRegisterFontsForURL
    register.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    register.restype = ctypes.c_bool
    for face in ("TitilliumWeb-Regular.ttf", "TitilliumWeb-Bold.ttf"):
        path = directory / face
        if path.is_file():
            encoded = os.fsencode(path)
            url = create_url(None, encoded, len(encoded), False)
            if url:
                try:
                    register(url, 1, None)  # Core Text process scope.
                finally:
                    cf.CFRelease(url)


def _reduce_motion() -> bool:
    try:
        from AppKit import NSWorkspace

        return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
    except (ImportError, AttributeError):
        return True


def tire_life_pct(wear_pct: float) -> float:
    return max(0.0, min(100.0, 100.0 - wear_pct))

def _clean_reason(reason: str, drv: DriverState) -> str:
    if drv.pit_queued or drv.pit_exit_pending:
        return " | ".join(p for p in reason.split(" | ") if p != FILLER_REASON)
    return reason


def format_console_summary(state: RaceState, advice: RaceAdvice) -> str:
    """Render a compact multi-line status block for terminal / headless runs."""
    sc_tag = " [SAFETY CAR]" if state.safety_car else ""
    lines = [
        f"=== LAP {state.lap}/{state.total_laps} | {state.weather.value} ({state.wetness_pct:.0f}%){sc_tag} | FOCUS: {advice.focus_driver} ===",
        _format_driver_line(state.driver1, advice.driver1),
        _format_driver_line(state.driver2, advice.driver2),
    ]
    return "\n".join(lines)


def _format_driver_line(drv, adv: DriverAdvice) -> str:
    if not drv.live_card_readable:
        return f" {drv.name} | Waiting for this driver’s card"
    focus_tag = "*" if adv.is_focus else " "
    ovt_tag = " + OVERTAKE" if adv.fire_overtake else ""
    pit_str = (
        f"PIT NOW -> {adv.next_compound.value if adv.next_compound else '?'}"
        if adv.pit_now
        else (
            f"Pit L{adv.planned_pit_lap}->{adv.next_compound.value}"
            if adv.planned_pit_lap and adv.next_compound
            else "No Pit"
        )
    )
    return (
        f"{focus_tag}{drv.name} L{adv.driver_lap} P{drv.position:<2} | {drv.tire.value:<6} {drv.wear_pct:4.0f}% | "
        f"Bat {drv.fuel_pct:4.0f}% | {adv.recommended_mode.clash_label}{ovt_tag} | "
        f"{pit_str} ({adv.reason})"
    )


class AdvisorOverlay:
    """Floating always-on-top HUD window displaying live strategy calls."""

    def __init__(self, track: TrackProfile | None = None, tick_ms: int = 400) -> None:
        self.track = track
        self.tick_ms = tick_ms
        config_dir = Path(__file__).resolve().parents[2] / "config"
        _register_overlay_fonts(config_dir / "fonts")
        self.root = tk.Tk()
        families = tkfont.families(self.root)
        self.interface_font = "Titillium Web" if "Titillium Web" in families else "SF Pro Text"
        self.display_font = next((family for family in ("Formula1", "Formula 1") if family in families),
                                 self.interface_font)
        self.reduce_motion = _reduce_motion()
        self.root.title("F1 Clash Strategy Advisor")
        self.root.attributes("-topmost", True)
        self.root.configure(bg=BG)
        self._base_h = 8 + HEAD_H + 8 + 2 * (CARD_H + 8) + RADIO_H + 8
        self.root.geometry(f"{WIDTH + 16}x{self._base_h}+20+60")
        self.root.resizable(False, False)

        self.header_var = tk.StringVar(value="")  # waiting / error message, shown in header
        self.track_var = tk.StringVar(value=track.name if track else "")
        self._race: dict = {}
        self._cards = [{"mode": "empty"}, {"mode": "empty"}]
        self._drawn: list = [None, None]
        self._anim_start: list = [None, None]
        self._radio = {"side": SIDE_TITLES[0], "pace": "", "text": ""}
        self._fonts: dict = {}
        self._build_ui()

    # ---- fonts -------------------------------------------------------------
    def _f(self, px: int, bold: bool = False, display: bool = False):
        family = self.display_font if display else self.interface_font
        return (family, -px, "bold" if bold else "normal")

    def _w(self, text: str, px: int, bold: bool = False) -> int:
        key = (px, bold)
        if key not in self._fonts:
            self._fonts[key] = tkfont.Font(root=self.root, family=self.interface_font, size=-px,
                                           weight="bold" if bold else "normal")
        return self._fonts[key].measure(text)

    # ---- layout --------------------------------------------------------------
    def _build_ui(self) -> None:
        body = tk.Frame(self.root, bg=BG)
        self.body = body
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        def canvas(height):
            c = tk.Canvas(body, width=WIDTH, height=height, bg=PANEL, highlightthickness=0, bd=0)
            c.pack(pady=(0, 8))
            return c

        self.head_cv = canvas(HEAD_H)
        self.card_cvs = [canvas(CARD_H), canvas(CARD_H)]
        self.radio_cv = canvas(RADIO_H)
        self._draw_head()
        for slot in range(2):
            self._draw_card(slot)
        self._draw_radio()
        self._show_setup(None)

    # ---- drawing primitives --------------------------------------------------
    def _t(self, cv, x, y, text, px, color, bold=False, anchor="w", **kw):
        return cv.create_text(x, y, text=text, fill=color, anchor=anchor, font=self._f(px, bold), **kw)

    def _lbl(self, cv, x, y, text, color=DIM, anchor="w"):
        return self._t(cv, x, y, text.upper(), 10, color, False, anchor)

    def _draw_head(self) -> None:
        cv = self.head_cv
        cv.delete("all")
        cv.create_text(16, 18, text="F1", fill=RED, anchor="w", font=self._f(20, True, True))
        cv.create_text(48, 18, text="CLASH", fill=TX, anchor="w", font=self._f(13, True, True))
        right = self.header_var.get() or self.track_var.get()
        self._lbl(cv, WIDTH - 16, 18, right[:44], anchor="e")
        cv.create_line(0, 36, WIDTH, 36, fill=EDGE)
        r = self._race
        cell = WIDTH / 4
        rain_in = r.get("countdown")
        rain_label = {True: "Rain in", False: "Dry in"}.get(r.get("next_rain"), "Next")
        cells = [("Lap", r.get("lap_text", "–"), TX), ("Rain", r.get("rain", "–"), WET_BLUE),
                 ("Track", r.get("temp", "–"), TX), (rain_label, _fmt_countdown(rain_in), TX)]
        for i, (label, value, color) in enumerate(cells):
            x = 16 if i == 0 else round(cell * i) + 12
            if i:
                cv.create_line(round(cell * i), 37, round(cell * i), HEAD_H, fill=EDGE)
            self._lbl(cv, x, 49, label)
            self._t(cv, x, 68, value, 17, color, True)

    def _call_progress(self, slot):
        """Return (wipe 0..1, brightness 0..1) for the BOX hero."""
        started = self._anim_start[slot]
        if started is None or self.reduce_motion:
            return 1.0, 0.0
        t = monotonic() - started
        wipe = min(1.0, t / .4)
        bright = 0.0
        if t > .4:
            phase = (t - .4) % .4
            bright = 0.0 if t >= 1.2 else 1 - abs(phase / .2 - 1)
        return wipe, bright

    def _draw_card(self, slot: int) -> None:
        v = self._cards[slot]
        wipe, bright = self._call_progress(slot)
        sig = (repr(sorted(v.items(), key=lambda kv: kv[0])), round(wipe, 2), round(bright, 2))
        if self._drawn[slot] == sig:
            return
        self._drawn[slot] = sig
        cv = self.card_cvs[slot]
        cv.delete("all")
        mode = v.get("mode", "empty")
        dim = mode in ("empty", "noread")
        box = v.get("kind") == "box"
        title = SIDE_TITLES[slot] + ("  ▸ FOCUS" if v.get("focus") else "")
        ink = FAINT if dim else TX
        # top row
        cv.create_rectangle(0, 0, 40, TOP_H, fill=RED if box else BOXBG, width=0)
        self._t(cv, 20, 16, v.get("pos", "–"), 15, FAINT if dim else TX, True, "center")
        cv.create_rectangle(52, 9, 55, 23, fill=FAINT if dim else TEAM, width=0)
        self._t(cv, 63, 16, title, 15, ink, True)
        tire = v.get("tire")
        if tire is not None:
            color = COMPOUND_COLORS[tire]
            label = v.get("tire_text", "")
            self._lbl(cv, WIDTH - 16, 16, label, anchor="e")
            rx = WIDTH - 16 - self._w(label, 10) - 8 - 20
            cv.create_oval(rx, 6, rx + 20, 26, outline=color, width=2)
            self._t(cv, rx + 10, 16, COMPOUND_LETTERS[tire], 11, color, True, "center")
        cv.create_line(0, TOP_H, WIDTH, TOP_H, fill=EDGE)
        # hero
        y0 = TOP_H + 1
        yc = y0 + HERO_H // 2
        if box:
            fill = _mix(RED, "#FFFFFF", .35 * bright) if bright else RED
            cv.create_rectangle(0, y0, WIDTH * wipe, y0 + HERO_H, fill=fill, width=0)
        call = v.get("call", "–")
        size = v.get("call_px", 32)
        ccolor = v.get("call_color", TX)
        if v.get("call_accent"):
            lead, accent = v["call"], v["call_accent"]
            self._t(cv, 16, yc, lead, size, TX, True)
            self._t(cv, 16 + self._w(lead, size, True), yc, accent, size, YELLOW, True)
        else:
            self._t(cv, 16, yc, call, size, ccolor, True)
        fit = v.get("fit")
        if fit:
            self._lbl(cv, WIDTH - 16, yc - 12, v.get("fit_label", "Fit"), "#FFFFFF" if box else DIM, "e")
            self._t(cv, WIDTH - 16, yc + 8, fit, 17, v.get("fit_color", TX), True, "e")
        cv.create_line(0, y0 + HERO_H, WIDTH, y0 + HERO_H, fill=EDGE)
        # body
        by = y0 + HERO_H + 1
        if mode == "setup":
            self._draw_setup_body(cv, v, by)
            return
        cv.create_line(112, by, 112, by + BODY_H, fill=EDGE)
        self._lbl(cv, 16, by + 16, "Tyre")
        life = v.get("life")
        base = FAINT if life is None else _wear_color(life)
        cx, top = 58, by + 28
        k = 84 / 96
        car = ORANGE if False else (TRACK if dim else TEAM)

        def R(x, y, w, h, fill):
            cv.create_rectangle(cx + (x - 24) * k, top + y * k, cx + (x + w - 24) * k, top + (y + h) * k,
                                fill=fill, width=0)

        R(19, 2, 10, 6, car); R(7, 7, 34, 4, car); R(6, 84, 36, 7, car)
        pts = [(21, 11), (27, 11), (29, 35), (33, 45), (33, 71), (28, 83), (20, 83), (15, 71), (15, 45), (19, 35)]
        cv.create_polygon([c for x, y in pts for c in (cx + (x - 24) * k, top + y * k)], fill=car, width=0)
        cv.create_oval(cx - 4 * k, top + 49 * k, cx + 4 * k, top + 61 * k, fill=PANEL, width=0)
        for x, y, w, h in ((3, 18, 8, 16), (37, 18, 8, 16), (2, 64, 9, 18), (37, 64, 9, 18)):
            R(x, y, w, h, base)
        pct = "–" if life is None else f"{life:.0f}"
        for ax, ay, anchor in ((16, top + 18, "w"), (100, top + 18, "e"), (16, top + 70, "w"), (100, top + 70, "e")):
            self._t(cv, ax, ay, pct, 11, base, True, anchor)
        for i in range(28):
            cv.create_rectangle(16 + i * 3, top + 92, 19 + i * 3, top + 95,
                                fill=_mix(GREEN, YELLOW, i / 13) if i < 14 else _mix(YELLOW, S_RED, (i - 14) / 13), width=0)
        if life is not None:
            mx = 16 + life / 100 * 84
            cv.create_rectangle(mx - 1, top + 88, mx + 1, top + 99, fill=TX, width=0)
        # power + cells
        power = v.get("power")
        self._lbl(cv, 125, by + 22, "⚡ Power")
        self._t(cv, 336, by + 22, "–" if power is None else f"{power:.0f}", 17, FAINT if dim else TX, True, "e")
        lit = 0 if power is None else min(10, max(0, round(power / 10)))
        lit_color = AMBER if power is not None and power < 25 else "#F2F4F8"
        cw = (336 - 128 - 27) / 10
        for i in range(10):
            x = 128 + i * (cw + 3)
            cy0, cy1, sk = by + 38, by + 54, 5
            cv.create_polygon(x + sk, cy0, x + cw + sk, cy0, x + cw, cy1, x, cy1,
                              fill=lit_color if i < lit else TRACK, width=0)
        # meta row
        my = by + BODY_H - 51
        cv.create_line(113, my, WIDTH, my, fill=EDGE)
        colw = (WIDTH - 113) / 3
        meta = [("Wear", "–" if life is None else f"{life:.0f}%", base), ("Stint", v.get("stint", "–"), TX),
                ("Pit", v.get("pit", "–"), v.get("pit_color", TX))]
        for i, (label, value, color) in enumerate(meta):
            x = 113 + colw * i
            if i:
                cv.create_line(x, my, x, by + BODY_H, fill=EDGE)
            self._lbl(cv, x + 12, my + 14, label)
            self._t(cv, x + 12, my + 33, value, 17, FAINT if dim and value == "–" else color, True)
        cv.create_line(0, by + BODY_H, WIDTH, by + BODY_H, fill=EDGE)
        # strategy strip
        sy = by + BODY_H + 1
        self._t(cv, 16, sy + 14, "STRATEGY", 10, GOLD)
        self._t(cv, WIDTH - 16, sy + 14, v.get("lap_text", "LAP – / –"), 10, DIM, False, "e")
        n = max(1, v.get("total", 0))
        gap = 2
        lw = (WIDTH - 32 - gap * (n - 1)) / n
        cur, pit_lap = v.get("lap"), v.get("pit_lap")
        ccol = COMPOUND_COLORS[tire] if tire is not None and not dim else FAINT
        for i in range(1, n + 1):
            x = 16 + (i - 1) * (lw + gap)
            done = cur is not None and i < cur
            now = cur is not None and i == cur
            if now:
                cv.create_rectangle(x, sy + 42, x + lw, sy + 56, fill=BOXBG, width=0)
            cv.create_rectangle(x, sy + 56, x + lw, sy + 59, fill=ccol if (done or now) else TRACK, width=0)
            self._t(cv, x + lw / 2, sy + 49, str(i), 10, ccol if (done or now) else FAINT, now, "center")
            if i == pit_lap:
                hot = v.get("kind") == "box"
                tw = self._w("PIT", 8, True) + 6
                cv.create_rectangle(x + lw / 2 - tw / 2, sy + 28, x + lw / 2 + tw / 2, sy + 39,
                                    fill=RED if hot else TX, width=0)
                self._t(cv, x + lw / 2, sy + 33, "PIT", 8, "#FFFFFF" if hot else PANEL, True, "center")

    def _draw_setup_body(self, cv, v, by) -> None:
        self._lbl(cv, 16, by + 16, "Pre-race plan", GOLD)
        for i, line in enumerate(v.get("plan_lines", [])[:4]):
            self._t(cv, 16, by + 40 + i * 22, line, 15, TX, True)
        self._t(cv, 16, by + BODY_H - 14, v.get("estimate", ""), 12, DIM)

    def _draw_radio(self) -> None:
        cv = self.radio_cv
        cv.delete("all")
        cv.create_rectangle(0, 0, WIDTH, 2, fill=TEAM, width=0)
        r = self._radio
        self._lbl(cv, 16, 18, f"Team radio · {r['side']}")
        self._t(cv, WIDTH - 16, 18, r["pace"].upper(), 10, GREEN, True, "e")
        text = r["text"]
        cv.create_text(16, 32, anchor="nw", width=WIDTH - 32, fill=TX if text else FAINT,
                       font=self._f(13), text=f"“{text[:120]}”" if text else "–")

    # ---- animation -----------------------------------------------------------
    def _animate(self, slot: int) -> None:
        self._draw_card(slot)
        started = self._anim_start[slot]
        if started is not None and monotonic() - started < 1.25 and self._cards[slot].get("kind") == "box":
            self.root.after(33, lambda: self._animate(slot))
        else:
            self._anim_start[slot] = None
            self._draw_card(slot)

    def _set_card(self, slot: int, view: dict) -> None:
        was_box = self._cards[slot].get("kind") == "box"
        self._cards[slot] = view
        if view.get("kind") == "box" and not was_box and not self.reduce_motion:
            self._anim_start[slot] = monotonic()
            self._animate(slot)
        else:
            if view.get("kind") != "box":
                self._anim_start[slot] = None
            self._draw_card(slot)

    # ---- state -> view -------------------------------------------------------
    def _show_setup(self, plan: PairedRacePlan | None) -> None:
        if plan is None:
            for slot in range(2):
                self._set_card(slot, {"mode": "empty", "kind": "wait", "call": "WAIT", "call_px": 24,
                                      "call_color": FAINT})
            self._radio.update(pace="", text="")
            self._draw_radio()
            return
        for slot, driver_plan in enumerate((plan.driver1, plan.driver2)):
            lines = [f"L{lap} → {tire.value.title()}"
                     for lap, (tire, _) in zip(driver_plan.pit_laps, driver_plan.stints[1:])]
            minutes, seconds = divmod(round(driver_plan.est_total_sec, 1), 60)
            start = driver_plan.stints[0][0]
            self._set_card(slot, {
                "mode": "setup", "kind": "advance", "call": "START ON", "call_px": 24, "fit_label": "Tyre",
                "fit": start.value, "fit_color": COMPOUND_COLORS[start], "tire": start,
                "tire_text": start.value, "plan_lines": lines or ["Run to finish"],
                "estimate": f"Est. {int(minutes)}:{seconds:04.1f}"})

    def _live_view(self, slot: int, drv: DriverState, adv: DriverAdvice, state: RaceState) -> dict:
        if not drv.live_card_readable:
            return {"mode": "noread", "kind": "wait", "call": "NO READ", "call_px": 24, "call_color": FAINT,
                    "total": state.total_laps, "lap_text": f"LAP {state.lap} / {state.total_laps}"}
        life = tire_life_pct(drv.wear_pct)
        v = {"mode": "live", "kind": "stay", "focus": adv.is_focus, "pos": str(drv.position),
             "tire": drv.tire, "tire_text": f"{drv.tire.value} · L{adv.driver_lap}", "life": life,
             "power": max(0.0, min(100.0, drv.fuel_pct)), "total": state.total_laps, "lap": adv.driver_lap,
             "lap_text": f"LAP {adv.driver_lap} / {state.total_laps}"}
        start = drv.last_pit_lap if drv.last_pit_lap is not None else 1
        on_set = max(1, adv.driver_lap - start + 1)
        v["stint"] = f"{on_set}/{adv.planned_pit_lap - start + 1}" if adv.planned_pit_lap else str(on_set)
        nxt = adv.next_compound
        if drv.pit_queued or drv.pit_exit_pending:
            v.update(kind="queued", call="QUEUED" if drv.pit_queued else "IN PIT", call_color=AMBER)
        elif adv.pit_now:
            v.update(kind="box", call="BOX BOX", pit=f"L{adv.driver_lap}", pit_color=S_RED,
                     pit_lap=adv.driver_lap)
        elif adv.planned_pit_lap and nxt:
            v.update(kind="advance", call="PIT ", call_accent=f"LAP {adv.planned_pit_lap}",
                     pit=f"L{adv.planned_pit_lap}", pit_color=YELLOW, pit_lap=adv.planned_pit_lap)
        else:
            v.update(kind="stay", call="STAY OUT", call_px=24, call_color=DIM)
        if nxt and v["kind"] in ("box", "advance"):
            v.update(fit=nxt.value, fit_color=TX if v["kind"] == "box" else COMPOUND_COLORS[nxt])
        return v

    def _show_live_pit(self, slot: int, driver: DriverState, advice: DriverAdvice) -> None:
        pass  # superseded by _live_view; kept for API compatibility

    def enable_race_markers(self, record: Callable[[str, str], bool]) -> None:
        status = tk.StringVar(value="1–2 Left  ·  3–4 Right  ·  Corner / straight  ·  5–6 Overtake")
        tk.Label(self.root, textvariable=status, fg=DIM, bg=BG, font=self._f(11)).pack(
            fill=tk.X, side=tk.BOTTOM, before=self.body
        )
        self.root.geometry(f"{WIDTH + 16}x{self._base_h + 22}+20+60")

        def mark(driver: str, event: str) -> None:
            if record(driver, event):
                status.set(f"Logged {driver} {event}  ·  1–2 Left  ·  3–4 Right  ·  5–6 Overtake")
            else:
                status.set("Race log unavailable")

        keys = (
            ("1", "D1", "corner"), ("2", "D1", "straight"),
            ("3", "D2", "corner"), ("4", "D2", "straight"),
            ("5", "D1", "overtake"), ("6", "D2", "overtake"),
        )
        for key, driver, event in keys:
            self.root.bind(f"<KeyPress-{key}>", lambda _, d=driver, e=event: mark(d, e))

    def update(self, state: RaceState, advice: RaceAdvice) -> None:
        self.header_var.set("")
        self._race = {
            "lap_text": f"{state.lap}" + f" / {state.total_laps}",
            "rain": f"{state.wetness_pct:.0f}%",
            "temp": "–" if state.temperature_c is None else f"{state.temperature_c:g}°",
            "countdown": state.weather_change_in_s, "next_rain": state.next_weather_rain,
        }
        self._draw_head()
        pairs = ((state.driver1, advice.driver1), (state.driver2, advice.driver2))
        for slot, (drv, adv) in enumerate(pairs):
            self._set_card(slot, self._live_view(slot, drv, adv, state))
        focus = next((i for i, (_, adv) in enumerate(pairs) if adv.is_focus), 0)
        drv, adv = pairs[focus]
        if drv.live_card_readable:
            self._radio.update(side=SIDE_TITLES[focus], pace=adv.recommended_mode.clash_label,
                               text=_clean_reason(adv.reason, drv))
        else:
            self._radio.update(side=SIDE_TITLES[focus], pace="", text="")
        self._draw_radio()

    def run_loop(self, step_fn: Callable[[], tuple[RaceState, RaceAdvice] | str | None],
                 track_label: Callable[[], str] | None = None,
                 setup_plan: Callable[[], PairedRacePlan | None] | None = None) -> None:
        def waiting(message: str) -> None:
            self.header_var.set(message)
            self._race = {}
            self._draw_head()
            self._show_setup(None)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="f1-advisor") as worker:
            pending = None
            started = 0.0

            def _tick() -> None:
                nonlocal pending, started
                elapsed_ms = (monotonic() - started) * 1000
                if pending is None and elapsed_ms >= self.tick_ms:
                    started = monotonic()
                    pending = worker.submit(step_fn)
                elif pending is not None and pending.done():
                    try:
                        res = pending.result()
                        if track_label:
                            self.track_var.set(track_label())
                        if isinstance(res, str) and elapsed_ms < 2500:
                            plan = setup_plan() if setup_plan else None
                            waiting(res.splitlines()[0] if plan else res)
                            if plan:
                                self._show_setup(plan)
                        elif res is not None and elapsed_ms < 2500:
                            self.update(*res)
                        else:
                            waiting("Waiting for a current race HUD")
                    except Exception as exc:
                        waiting(f"Capture/Read error: {exc}")
                    pending = None
                elif pending is not None and elapsed_ms >= 2500:
                    waiting("Waiting for a current race HUD")
                self.root.after(40, _tick)

            self.root.after(50, _tick)
            self.root.mainloop()
