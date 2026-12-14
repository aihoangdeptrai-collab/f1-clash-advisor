"""Command-line interface for F1 Clash Strategy Advisor."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import asdict, replace
from threading import Lock

from .capture import FileCaptureSource, WindowCaptureSource, crop_frame, list_windows
from .overlay import AdvisorOverlay, format_console_summary
from .pre_race import parse_tire_option_spec, plan_paired_race
from .report import format_calibration, format_report, race_log_directory, read_races
from .start_screen import read_start_screen, recognize_circuit
from .state import OvertakeState, PaceMode, StateTracker, TireCompound, WeatherCondition, estimate_time_to_wet
from .strategy import StrategyAdvisor, TrackProfile
from .vision import HUDReader, ROIConfig


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def build_parser() -> argparse.ArgumentParser:
    cfg_dir = _default_config_dir()
    parser = argparse.ArgumentParser(
        prog="f1-advisor",
        description="Real-time screen reader and strategy advisor for F1 Clash on macOS.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("windows", help="List visible macOS windows to capture.")
    report = sub.add_parser("report", help="Summarize lap times and pace for recent races.")
    report.add_argument("--log", type=Path, help="Select a live JSONL log.")
    report.add_argument("--races", type=int, default=2, help="Maximum races to summarize.")
    fit = sub.add_parser("calibration-report", help="Measure logged field coverage and observed pace by compound and mode.")
    fit.add_argument("--log", type=Path, action="append", help="Select a live JSONL log. Repeat to compare logs.")

    cal = sub.add_parser("calibrate", help="Interactively adjust HUD bounding boxes.")
    cal.add_argument("--window", default=None, help="macOS window name/owner (e.g., 'QuickTime Player').")
    cal.add_argument("--source", default=None, help="Path to a race screenshot or video file.")
    cal.add_argument("--rois", default=str(cfg_dir / "rois.json"), help="Path to rois.json.")

    pre = sub.add_parser("pre-race", help="Compute optimal 1-stop/2-stop starting compounds from pre-race tire cards.")
    pre.add_argument("--track", default="baku", help="Track key from config/tracks.json.")
    pre.add_argument("--tracks", default=str(cfg_dir / "tracks.json"), help="Path to tracks.json.")
    pre.add_argument("--laps", type=int, default=None, help="Override race lap count.")
    pre.add_argument("--weather", default="DRY", choices=["DRY", "DAMP", "RAIN", "HEAVY_RAIN"], help="Track weather.")
    pre.add_argument("--d1", nargs="+", required=True, help="D1 tire specs, e.g. S:2-2:33.5 M:2-3:34.2 H:3-4:35.0")
    pre.add_argument("--d2", nargs="+", required=True, help="D2 tire specs, e.g. S:2-2:33.8 M:2-3:34.4 H:3-4:35.2")

    run = sub.add_parser("run", help="Run the live strategy advisor.")
    run.add_argument("--window", default="QuickTime Player", help="macOS window name/owner.")
    run.add_argument("--source", default=None, help="Optional offline image/video path instead of live capture.")
    run.add_argument("--crop", nargs=4, type=float, default=None, metavar=("X", "Y", "W", "H"), help="Optional normalized crop [x y w h] for split-screen videos.")
    run.add_argument("--track", default="auto", help="Track key, or auto to read the starting-tire screen.")
    run.add_argument("--layout", choices=["portrait", "broadcast"], default="portrait")
    run.add_argument("--rois", default=str(cfg_dir / "rois.json"), help="Path to rois.json.")
    run.add_argument("--tracks", default=str(cfg_dir / "tracks.json"), help="Path to tracks.json.")
    run.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate.")
    run.add_argument("--headless", action="store_true", help="Print advice to terminal instead of floating overlay.")
    run.add_argument("--mute", action="store_true", help="Disable spoken calls in the live overlay.")
    for command in (pre, run):
        command.add_argument("--crew-stop-sec", type=float, help="Your crew's displayed average stationary pit time.")
        command.add_argument("--pit-transit-sec", type=float, help="Net track time lost in the pit lane, excluding service.")
    logging = run.add_mutually_exclusive_group()
    logging.add_argument("--race-log", type=Path, help="Write a new JSONL race log at this path.")
    logging.add_argument("--no-race-log", action="store_true", help="Disable live race logging.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    crew_stop = getattr(args, "crew_stop_sec", None)
    pit_transit = getattr(args, "pit_transit_sec", None)
    if crew_stop is not None and not 0 < crew_stop <= 60:
        parser.error("--crew-stop-sec must be between 0 and 60 seconds, excluding zero.")
    if pit_transit is not None and (crew_stop is None or not 0 <= pit_transit <= 120):
        parser.error("--pit-transit-sec requires --crew-stop-sec and must be 0–120 seconds.")
    stack_penalty = crew_stop if crew_stop is not None else 4.0

    if args.command == "calibration-report":
        paths = args.log or sorted(race_log_directory().glob("*.jsonl"))
        if not paths or any(not path.is_file() for path in paths):
            parser.error("Select an existing live race log.")
        print(format_calibration(paths))
        return 0

    if args.command == "report":
        if args.races < 1:
            parser.error("--races must be positive")
        paths = [args.log] if args.log else sorted(
            race_log_directory().glob("*.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True
        )
        remaining = args.races
        reports = []
        for path in paths:
            try:
                races = read_races(path)
            except (OSError, ValueError) as exc:
                if args.log:
                    print(f"Could not read race log: {exc}", file=sys.stderr)
                    return 2
                continue
            if races:
                reports.append(format_report(path, races, remaining))
                remaining -= len(races)
                if remaining <= 0:
                    break
        if reports:
            print("\n\n".join(reversed(reports)))
            return 0
        print("No readable race samples in the selected logs.", file=sys.stderr)
        return 1

    if args.command == "windows":
        for win in list_windows():
            print(f"{win.owner} | {win.title!r} ({win.width}x{win.height} at {win.x},{win.y})")
        return 0

    if args.command == "calibrate":
        from .calibrate import run_calibrator

        return run_calibrator(
            rois_path=Path(args.rois),
            window_query=args.window,
            source_path=args.source,
        )

    if args.command == "pre-race":
        tracks = TrackProfile.load_all(args.tracks)
        if args.track not in tracks:
            print(
                f"Unknown track {args.track!r}. Available: {', '.join(sorted(tracks))}",
                file=sys.stderr,
            )
            return 2
        track = tracks[args.track]
        if pit_transit is not None:
            track = replace(track, pit_loss_sec=pit_transit + crew_stop)
        total_laps = args.laps or track.laps
        d1_opts = [parse_tire_option_spec(s) for s in args.d1]
        d2_opts = [parse_tire_option_spec(s) for s in args.d2]
        plan = plan_paired_race(
            total_laps=total_laps,
            d1_options=d1_opts,
            d2_options=d2_opts,
            pit_loss_sec=track.modeled_pit_loss_sec,
            weather=WeatherCondition(args.weather),
            double_stack_penalty_sec=stack_penalty,
            prefer_one_stop=track.series != 5 and not track.compare_two_stops,
            hard_stretch_sec=track.hard_stretch_sec,
        )
        print(f"Track: {track.name} ({total_laps} laps) | Car: {track.favored_car_stat} | Driver: {track.favored_driver_stat}")
        if track.strategy_note:
            print(f"Tip: {track.strategy_note}")
        print(f"D1 -> {plan.driver1.format_short()}")
        print(f"D2 -> {plan.driver2.format_short()}")
        if plan.stacking_penalty_sec > 0:
            print("Warning: both drivers share a pit lap; expect double-stacking unless staggered.")
        return 0

    if args.command == "run":
        rois = Path(args.rois)
        if args.layout == "broadcast" and rois == _default_config_dir() / "rois.json":
            rois = rois.with_name("rois-video.json")
        roi_cfg = ROIConfig.from_file(rois)
        tracks = TrackProfile.load_all(args.tracks)
        if pit_transit is not None:
            tracks = {key: replace(value, pit_loss_sec=pit_transit + crew_stop) for key, value in tracks.items()}
        if args.track != "auto" and args.track not in tracks:
            print(
                f"Unknown track {args.track!r}. Available: {', '.join(sorted(tracks))}",
                file=sys.stderr,
            )
            return 2

        track = tracks.get(args.track, tracks["default"])
        tracker = StateTracker(default_total_laps=track.laps)
        advisor = StrategyAdvisor(track)
        reader = HUDReader(roi_cfg, reuse_unchanged=True)
        track_ready = args.track != "auto"
        on_start_screen = False
        frame_setup_plan = None

        crop_norm = tuple(args.crop) if args.crop else None
        source = (
            FileCaptureSource(args.source, sample_fps=args.fps, crop_norm=crop_norm)
            if args.source
            else WindowCaptureSource(args.window, crop_norm=crop_norm)
        )

        def analyze(frame, sample=None):
            nonlocal track, tracker, advisor, track_ready, on_start_screen, frame_setup_plan
            frame_setup_plan = None
            observation = reader.read_frame(frame, require_race_lap=True)
            if sample is not None:
                sample["observed"] = asdict(observation)
            cards = (observation.driver1, observation.driver2)
            if observation.lap is None or not any(card.readable() for card in cards):
                setup = read_start_screen(frame, reader.ocr_fn, tracks, broadcast=args.layout == "broadcast")
                if sample is not None and setup is not None:
                    sample["setup"] = asdict(setup)
                if setup is None:
                    return "Waiting for a readable race HUD"
                key = setup.track if args.track == "auto" else args.track
                if not setup.laps:
                    return "Starting tires visible. Waiting for lap count"
                key = key or "default"
                if not on_start_screen or track.name != tracks[key].name or track.laps != setup.laps:
                    track = replace(tracks[key], laps=setup.laps)
                    tracker = StateTracker(default_total_laps=track.laps)
                    advisor = StrategyAdvisor(track)
                    if sample is not None:
                        sample["new_setup"] = True
                on_start_screen = True
                track_ready = True
                weather = setup.weather_estimate()
                if weather is None:
                    return f"{track.name} · {track.laps} laps\nWaiting for both drivers’ tire cards"
                try:
                    plan = plan_paired_race(
                        track.laps, list(setup.options[0]), list(setup.options[1]),
                        track.modeled_pit_loss_sec, weather,
                        double_stack_penalty_sec=stack_penalty,
                        prefer_one_stop=track.series != 5 and not track.compare_two_stops,
                        hard_stretch_sec=track.hard_stretch_sec,
                    )
                except ValueError:
                    return f"{track.name} · {track.laps} laps\nNo feasible plan from the displayed ranges"
                advisor.starting_plan = plan
                advisor.starting_weather = weather
                advisor.starting_tire_cards = setup.options
                frame_setup_plan = plan
                if sample is not None:
                    sample["starting_plan"] = asdict(plan)
                split_warning = "\nSame pit lap: leave space between cars" if plan.stacking_penalty_sec else ""
                return (f"{track.name} · {track.laps} laps · assumes starting conditions hold\n"
                        f"Left: {plan.driver1.format_short()}\nRight: {plan.driver2.format_short()}{split_warning}")
            if not track_ready:
                key = None
                if args.layout == "portrait":
                    circuit_label = crop_frame(frame, (0.0, .152, .34, .041))
                    key = recognize_circuit(reader.ocr_fn(circuit_label), tracks)
                if not observation.total_laps:
                    return "Race HUD visible. Waiting for lap count"
                track = replace(tracks[key or "default"], laps=observation.total_laps)
                tracker = StateTracker(default_total_laps=track.laps)
                advisor = StrategyAdvisor(track)
                track_ready = True
            on_start_screen = False
            captured_s = sample["captured_s"] if sample is not None else time.monotonic()
            state = tracker.update(observation, captured_s=captured_s)
            if sample is not None:
                sample["observed"]["driver1"]["tire_held"] = state.driver1.tire_held
                sample["observed"]["driver2"]["tire_held"] = state.driver2.tire_held
            for driver, card in zip((state.driver1, state.driver2), cards, strict=True):
                driver.live_card_readable = card.readable(tire_held=driver.tire_held)
                if card.overtake == OvertakeState.UNKNOWN:
                    driver.overtake = OvertakeState.UNKNOWN
            return state, advisor.advise(state)

        race_log = None
        log_lock = Lock()
        log_origin = time.monotonic()
        voice_enabled = not (args.mute or args.headless or args.source)
        speech = None
        speech_is_pit = False
        spoken_pits = set()
        queued_reads = {"driver1": 0, "driver2": 0}
        preview_candidates = {}
        overtake_reads = {"driver1": 0, "driver2": 0}
        spoken_plan = None
        opening_start_s = None
        opening_released = False
        wet_reads = 0
        dry_surface_reads = 0
        rain_reads = 0
        dry_weather_reads = 0
        damp_reads = 0
        rain_announced = False
        drying_announced = False
        wet_projection_announced = False
        wetness_samples = deque()
        reported_pits = {"driver1": 0, "driver2": 0}
        pending_completions = {}
        completion_radio = deque()
        last_race_read_s = None
        race_hud_lost = False
        race_hud_on_final_lap = False

        def speak(message, *, pit_call=False):
            nonlocal speech, speech_is_pit
            if speech is not None and speech.poll() is None:
                speech.terminate()
            try:
                speech = subprocess.Popen(["/usr/bin/say", "-r", "205", message])
                speech_is_pit = pit_call
            except OSError as exc:
                print(f"Race voice unavailable: {exc}", file=sys.stderr)

        def speak_sample(sample, result):
            nonlocal spoken_plan, wet_reads, dry_surface_reads, rain_reads, dry_weather_reads
            nonlocal rain_announced, wet_projection_announced
            nonlocal drying_announced, damp_reads
            nonlocal opening_start_s, opening_released
            observed = sample.get("observed", {})
            raining = observed.get("weather") in (WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN)
            wet_reads = wet_reads + 1 if raining else 0
            dry_surface_reads = dry_surface_reads + 1 if observed.get("weather") == WeatherCondition.DRY else 0
            if sample.get("new_setup"):
                spoken_pits.clear()
                preview_candidates.clear()
                for slot in queued_reads:
                    queued_reads[slot] = 0
                    overtake_reads[slot] = 0
                spoken_plan = None
                opening_start_s = None
                opening_released = False
                rain_reads = dry_weather_reads = 0
                wet_reads = dry_surface_reads = 0
                rain_announced = False
                drying_announced = False
                wet_projection_announced = False
            plan = sample.get("starting_plan")
            if plan is not None:
                signature = (track.name, *(plan[slot]["stints"] for slot in ("driver1", "driver2")))
                if signature != spoken_plan:
                    spoken_plan = signature
                    calls = []
                    for side, slot in (("Left", "driver1"), ("Right", "driver2")):
                        first_tire = plan[slot]["stints"][0][0].value.lower()
                        stops = plan[slot]["pit_laps"]
                        first_stop = f"Box lap {stops[0]}." if stops else "Run to the finish."
                        stop_count = f"{len(stops)} stop" if stops else "No stop"
                        calls.append(f"{side}, {first_tire}. {stop_count}. {first_stop}")
                    calls.append("Full throttle at lights out.")
                    message = " ".join(calls)
                    sample["spoken_call"] = message
                    speak(message)
            if isinstance(result, str):
                rain_reads = dry_weather_reads = 0
                damp_reads = 0
                preview_candidates.clear()
                for slot in queued_reads:
                    queued_reads[slot] = 0
                    overtake_reads[slot] = 0
                return
            state, advice = result
            if spoken_plan is not None and opening_start_s is None and state.lap == 1:
                opening_start_s = sample["captured_s"]
            pit_call_in_progress = speech_is_pit and speech is not None and speech.poll() is None
            rain_status = observed.get("rain_reported")
            rain_reads = rain_reads + 1 if rain_status is True else 0
            dry_weather_reads = dry_weather_reads + 1 if rain_status is False else 0
            wetness = observed.get("wetness_pct")
            damp_read = rain_status is False and wetness is not None and 5 <= wetness < 25
            damp_reads = damp_reads + 1 if damp_read else 0
            if dry_weather_reads >= 3:
                rain_announced = False
                if observed.get("wetness_pct") == 0:
                    wet_projection_announced = False
            immediate = []
            confirmations = []
            if not pit_call_in_progress:
                while completion_radio:
                    captured_s, side, tire = completion_radio.popleft()
                    if sample["captured_s"] - captured_s <= 5:
                        confirmations.append(f"{side}, {tire.lower()} tires fitted.")
            upcoming = []
            conserve = []
            for side, slot in (("Left", "driver1"), ("Right", "driver2")):
                call = getattr(advice, slot)
                compound = call.next_compound
                driver = getattr(state, slot)
                stint = (track.name, slot, driver.pit_stops)
                queued = observed.get(slot, {}).get("pit_queued") is True
                queued_reads[slot] = queued_reads[slot] + 1 if queued else 0
                if queued:
                    preview_candidates.pop(slot, None)
                    key = (*stint, "queued")
                    if not pit_call_in_progress and queued_reads[slot] >= 2 and key not in spoken_pits:
                        spoken_pits.add(key)
                        confirmations.append(f"{side} pit queued.")
                    continue
                if call.holding_for_slicks:
                    preview_candidates.pop(slot, None)
                    key = (*stint, "hold_for_slicks")
                    if key not in spoken_pits and not pit_call_in_progress:
                        spoken_pits.add(key)
                        upcoming.append(f"{side}, stay out. Slick window approaching.")
                    continue
                laps_until_pit = (call.planned_pit_lap - call.driver_lap
                                  if call.planned_pit_lap is not None else None)
                if (not call.pit_now and compound == driver.tire and driver.wear_pct <= 20
                        and driver.last_pit_lap == call.driver_lap):
                    preview_candidates.pop(slot, None)
                    continue
                if call.stretch_stint and observed.get(slot, {}).get("mode") in (PaceMode.NORMAL, PaceMode.BOOST):
                    key = (track.name, slot, driver.pit_stops, call.planned_pit_lap, "stretch")
                    if key not in spoken_pits:
                        conserve.append((key, f"{side}, charge to stretch the tires."))
                if compound is None or not (call.pit_now or laps_until_pit in (1, 2)):
                    preview_candidates.pop(slot, None)
                    continue
                if compound == TireCompound.WET and wet_reads < 2:
                    continue
                if pit_call_in_progress and not call.pit_now:
                    continue
                if call.pit_now:
                    wet_tire = compound == TireCompound.WET
                    key = (*stint, "box_now", wet_tire)
                    if not wet_tire and (*stint, "box_now", True) in spoken_pits and dry_surface_reads < 2:
                        continue
                else:
                    key = (*stint, "preview", laps_until_pit)
                    candidate = (key, call.planned_pit_lap, compound)
                    if preview_candidates.get(slot) != candidate:
                        preview_candidates[slot] = candidate
                        continue
                if key not in spoken_pits:
                    spoken_pits.add(key)
                    if call.pit_now:
                        immediate.append(f"{side}, box this lap for {compound.value.lower()} tires.")
                    elif laps_until_pit == 2:
                        upcoming.append(f"{side}, plan to box lap {call.planned_pit_lap} for {compound.value.lower()} tires.")
                    else:
                        upcoming.append(f"{side}, box next lap for {compound.value.lower()} tires.")
            calls = immediate + confirmations + upcoming
            if pit_call_in_progress and not immediate:
                return
            if (not calls and not opening_released and opening_start_s is not None
                    and state.lap == 1 and sample["captured_s"] - opening_start_s >= 8):
                opening_released = True
                if sample["captured_s"] - opening_start_s <= 16:
                    pushing = [
                        side for side, slot in (("Left", "driver1"), ("Right", "driver2"))
                        if getattr(state, slot).live_card_readable
                        and not getattr(state, slot).pit_queued
                        and observed.get(slot, {}).get("mode") == PaceMode.BOOST
                    ]
                    if pushing:
                        driver = "Both cars" if len(pushing) == 2 else pushing[0]
                        calls.append(f"{driver}, back to normal.")
            if not calls and conserve:
                key, message = conserve[0]
                spoken_pits.add(key)
                calls.append(message)
            if rain_reads >= 2 and not rain_announced:
                rain_announced = True
                if wetness is not None and wetness < 25 and not immediate:
                    calls.insert(0, f"Rain starting. Track {wetness:.0f} percent wet.")
            if wet_reads >= 2:
                drying_announced = False
            if (not calls and not drying_announced and damp_reads >= 3
                    and state.weather == WeatherCondition.DAMP and state.lap < state.total_laps
                    and any(d.live_card_readable and d.tire == TireCompound.WET
                            for d in (state.driver1, state.driver2))):
                drying_announced = True
                calls.append("Track drying. Stay on wets for now.")
            wet_in = sample.get("projected_wet_in_s")
            if (not calls and not wet_projection_announced and wet_in is not None
                    and 5 <= wet_in <= 35 and state.lap < state.total_laps
                    and any(d.live_card_readable and d.tire != TireCompound.WET and not d.pit_queued
                            for d in (state.driver1, state.driver2))):
                wet_projection_announced = True
                calls.append(f"Track getting wetter. Wets may be needed in about {5 * round(wet_in / 5)} seconds.")
            for side, slot in (("Left", "driver1"), ("Right", "driver2")):
                call = getattr(advice, slot)
                ready = call.fire_overtake and observed.get(slot, {}).get("overtake") == OvertakeState.READY
                overtake_reads[slot] = overtake_reads[slot] + 1 if ready else 0
                key = (track.name, slot, call.driver_lap, "overtake")
                if not calls and overtake_reads[slot] >= 2 and key not in spoken_pits:
                    spoken_pits.add(key)
                    calls.append(f"{side}, overtake ready. Use on a long straight if a pass opens.")
            if calls:
                message = " ".join(calls)
                sample["spoken_call"] = message
                speak(message, pit_call=bool(immediate))

        def check_race_signal(sample, result=None):
            nonlocal last_race_read_s, race_hud_lost, race_hud_on_final_lap
            timestamp = sample.get("captured_s", sample["capture_started_s"])
            if sample.get("new_setup"):
                last_race_read_s = None
                race_hud_lost = race_hud_on_final_lap = False
            if isinstance(result, tuple):
                state, _ = result
                last_race_read_s = timestamp
                race_hud_on_final_lap = state.lap >= state.total_laps
                if race_hud_lost:
                    race_hud_lost = False
                    sample["race_signal"] = "recovered"
                    if not sample.get("spoken_call") and not race_hud_on_final_lap:
                        sample["spoken_call"] = "Race feed restored."
                        speak(sample["spoken_call"])
                return
            if (last_race_read_s is not None and not race_hud_lost and not race_hud_on_final_lap
                    and timestamp - last_race_read_s >= 6):
                race_hud_lost = True
                sample["race_signal"] = "lost"
                sample["spoken_call"] = "Race feed lost. Check the game."
                speak(sample["spoken_call"])

        def write_log(entry):
            nonlocal race_log
            with log_lock:
                if race_log is None:
                    return False
                try:
                    race_log.write(json.dumps(entry, separators=(",", ":")) + "\n")
                    return True
                except OSError as exc:
                    print(f"Race logging stopped: {exc}", file=sys.stderr)
                    with suppress(OSError):
                        race_log.close()
                    race_log = None
                    return False

        def run_sample(grab):
            if race_log is None and not voice_enabled:
                return analyze(grab())
            started = time.monotonic()
            sample = {"capture_started_s": round(started - log_origin, 4)}
            try:
                frame = grab()
                captured = time.monotonic()
                sample["captured_at_utc"] = datetime.now(timezone.utc).isoformat()
                sample["captured_s"] = round(captured - log_origin, 4)
                result = analyze(frame, sample)
                if sample.get("new_setup"):
                    wetness_samples.clear()
                    pending_completions.clear()
                    completion_radio.clear()
                    for slot in reported_pits:
                        reported_pits[slot] = 0
                wetness = sample.get("observed", {}).get("wetness_pct")
                while wetness_samples and captured - wetness_samples[0][0] > 12:
                    wetness_samples.popleft()
                if wetness is not None:
                    if wetness_samples and captured - wetness_samples[-1][0] > 4:
                        wetness_samples.clear()
                    wetness_samples.append((captured, wetness))
                    wet_in = estimate_time_to_wet(list(wetness_samples))
                    if wet_in is not None and wetness < 25:
                        sample["projected_wet_in_s"] = round(wet_in, 1)
                if isinstance(result, str):
                    sample["status"] = result
                else:
                    state, advice = result
                    sample["tracked"] = asdict(state)
                    sample["advice"] = asdict(advice)
                    for side, slot in (("Left", "driver1"), ("Right", "driver2")):
                        driver = getattr(state, slot)
                        observed = sample["observed"][slot]
                        previous = reported_pits[slot]
                        if driver.pit_stops < previous:
                            reported_pits[slot] = driver.pit_stops
                        tire = observed["tire"]
                        wear = observed["wear_pct"]
                        if (driver.pit_stops <= reported_pits[slot] or not driver.live_card_readable
                                or tire == TireCompound.UNKNOWN or tire != driver.tire
                                or observed["pit_queued"] is not False
                                or wear is None or wear > 20):
                            pending_completions.pop(slot, None)
                            continue
                        candidate = (driver.pit_stops, tire)
                        if pending_completions.get(slot) != candidate:
                            pending_completions[slot] = candidate
                            continue
                        reported_pits[slot] = driver.pit_stops
                        pending_completions.pop(slot, None)
                        sample.setdefault("completed_pits", []).append({
                            "driver": slot, "lap": driver.lap, "tire": tire, "stop": driver.pit_stops,
                        })
                        if voice_enabled:
                            completion_radio.append((sample["captured_s"], side, tire.value))
                if voice_enabled and time.monotonic() - started < 2.5:
                    speak_sample(sample, result)
                    check_race_signal(sample, result)
                return result
            except Exception as exc:
                sample["error"] = str(exc)
                if voice_enabled:
                    check_race_signal(sample)
                raise
            finally:
                sample["track"] = track.name if track_ready else None
                sample["analysis_finished_s"] = round(time.monotonic() - log_origin, 4)
                write_log(sample)

        def mark_event(driver, event):
            return write_log({
                "type": "manual_marker",
                "marked_s": round(time.monotonic() - log_origin, 4),
                "marked_at_utc": datetime.now(timezone.utc).isoformat(),
                "track": track.name if track_ready else None,
                "driver": driver,
                "event": event,
            })

        def print_frame(grab):
            result = run_sample(grab)
            print(result if isinstance(result, str) else format_console_summary(*result))
            print("-" * 60)

        try:
            log_path = args.race_log
            if log_path is None and not args.source:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                log_path = race_log_directory() / f"{stamp}-{os.getpid()}.jsonl"
            if log_path is not None and not args.no_race_log:
                try:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    race_log = log_path.open("x", encoding="utf-8", buffering=1)
                    race_log.write(json.dumps({
                        "schema": 2,
                        "source": "replay" if args.source else "live",
                        "layout": args.layout,
                        "target_fps": args.fps,
                    }) + "\n")
                    print(f"Race log: {log_path}", file=sys.stderr)
                except OSError as exc:
                    print(f"Race logging unavailable: {exc}", file=sys.stderr)
                    if race_log is not None:
                        race_log.close()
                        race_log = None
            if args.headless:
                if isinstance(source, FileCaptureSource):
                    for frame in source.frames():
                        print_frame(lambda: frame)
                else:
                    interval = 1.0 / max(0.2, args.fps)
                    while True:
                        print_frame(source.grab)
                        time.sleep(interval)
                return 0

            overlay = AdvisorOverlay(track=track, tick_ms=int(1000 / max(0.2, args.fps)))
            if race_log is not None and not args.source:
                overlay.enable_race_markers(mark_event)

            overlay.run_loop(lambda: run_sample(source.grab), track_label=lambda: track.name,
                             setup_plan=lambda: frame_setup_plan)
            return 0
        except KeyboardInterrupt:
            return 0
        finally:
            source.close()
            if speech is not None and speech.poll() is None:
                speech.terminate()
            if race_log is not None:
                race_log.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
