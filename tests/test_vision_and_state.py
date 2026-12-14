"""Tests for vision classifiers, OCR parsers, and temporal state tracking."""

from __future__ import annotations

import numpy as np

from f1_advisor.state import (
    DriverObservation,
    OvertakeState,
    PaceMode,
    RaceObservation,
    StateTracker,
    TireCompound,
    WeatherCondition,
    estimate_time_to_wet,
)
from f1_advisor.vision import (
    HUDReader,
    ROIConfig,
    classify_overtake_state,
    classify_pace_mode,
    classify_tire_compound,
    classify_next_weather_icon,
    classify_weather,
    estimate_bar_fill_pct,
    parse_driver_lap_text,
    parse_lap_text,
    parse_percentage_text,
    parse_position_text,
)


def _solid_bgr(b: int, g: int, r: int, size: tuple[int, int] = (40, 40)) -> np.ndarray:
    img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    img[:, :] = (b, g, r)
    return img


def test_lap_reader_retries_a_retina_crop_at_half_scale() -> None:
    def ocr(crop: np.ndarray) -> str:
        return "2/3" if crop.shape[:2] == (24, 30) else ""

    reader = HUDReader(ROIConfig({"lap": [0, 0, 1, 1]}), ocr)
    observation = reader.read_frame(_solid_bgr(0, 0, 0, (48, 60)), require_race_lap=True)
    assert (observation.lap, observation.total_laps) == (2, 3)


def test_text_parsers() -> None:
    assert parse_lap_text("LAP 3/8") == (3, 8)
    assert parse_lap_text("l / 9") == (1, 9)
    assert parse_lap_text("113") == (1, 3)
    assert parse_lap_text("213") == (2, 3)
    assert parse_lap_text("812") == (None, None)
    assert parse_lap_text("garbage") == (None, None)

    assert parse_position_text("P4") == 4
    assert parse_position_text("12") == 12
    assert parse_position_text("26") == 26
    assert parse_position_text("P99") is None

    assert parse_percentage_text("74%") == 74.0
    assert parse_percentage_text("wear 28") == 28.0
    assert parse_percentage_text("150%") is None

    assert parse_driver_lap_text("L4") == 4
    assert parse_driver_lap_text("LAP 5") == 5
    assert parse_driver_lap_text("4/8") == 4


def test_tire_compound_color_classification() -> None:
    assert classify_tire_compound(_solid_bgr(20, 20, 230)) == TireCompound.SOFT
    assert classify_tire_compound(_solid_bgr(15, 220, 235)) == TireCompound.MEDIUM
    assert classify_tire_compound(_solid_bgr(235, 235, 235)) == TireCompound.HARD
    assert classify_tire_compound(_solid_bgr(40, 210, 40)) == TireCompound.INTER
    assert classify_tire_compound(_solid_bgr(230, 110, 20)) == TireCompound.WET


def test_pace_mode_and_overtake_classification() -> None:
    assert classify_pace_mode(_solid_bgr(0, 0, 0), "FULL THROTTLE") == PaceMode.BOOST
    assert classify_pace_mode(_solid_bgr(0, 0, 0), "CHARGING") == PaceMode.CONSERVE
    assert classify_pace_mode(_solid_bgr(20, 30, 235), "") == PaceMode.BOOST
    assert classify_pace_mode(_solid_bgr(230, 130, 20), "") == PaceMode.CONSERVE
    assert classify_pace_mode(_solid_bgr(20, 220, 235), "") == PaceMode.NORMAL

    assert classify_overtake_state(_solid_bgr(0, 0, 0), "OVERTAKE READY") == OvertakeState.READY
    assert classify_overtake_state(_solid_bgr(0, 0, 0), "ACTIVE") == OvertakeState.ACTIVE
    assert classify_overtake_state(_solid_bgr(20, 20, 20), "") == OvertakeState.UNAVAILABLE


def test_bar_fill_estimation() -> None:
    bar = np.zeros((20, 100, 3), dtype=np.uint8)
    assert estimate_bar_fill_pct(bar) == 0.0

    bar[:, :50] = (0, 220, 0)
    assert estimate_bar_fill_pct(bar) == 50.0

    bar[:, :] = (0, 220, 0)
    assert estimate_bar_fill_pct(bar) == 100.0


def test_hud_reader_with_mock_ocr() -> None:
    rois = ROIConfig(
        {
            "lap": [0.4, 0.0, 0.2, 0.1],
            "weather": [0.6, 0.0, 0.2, 0.1],
            "safety_car": [0.4, 0.1, 0.2, 0.1],
            "d1_pos": [0.0, 0.1, 0.1, 0.1],
            "d1_tire": [0.1, 0.1, 0.1, 0.1],
            "d1_wear": [0.2, 0.1, 0.1, 0.1],
            "d1_fuel": [0.0, 0.2, 0.2, 0.05],
            "d1_mode": [0.0, 0.25, 0.2, 0.05],
            "d2_pos": [0.0, 0.4, 0.1, 0.1],
            "d2_tire": [0.1, 0.4, 0.1, 0.1],
            "d2_wear": [0.2, 0.4, 0.1, 0.1],
            "d2_fuel": [0.0, 0.5, 0.2, 0.05],
            "d2_mode": [0.0, 0.55, 0.2, 0.05],
        }
    )
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    # Paint D1 tire soft (red), D2 tire medium (yellow).
    frame[20:40, 40:80] = (20, 20, 230)
    frame[80:100, 40:80] = (15, 220, 235)
    # Paint D1 fuel bar at 75%.
    frame[40:50, 0:60] = (0, 220, 250)

    responses = iter(
        [
            "LAP 4/8",
            "RAIN 40%",
            "",
            "P3",
            "",
            "62%",
            "",
            "BOOST",
            "P7",
            "",
            "35%",
            "",
            "NORMAL",
        ]
    )
    reader = HUDReader(rois, ocr_fn=lambda _crop: next(responses))
    obs = reader.read_frame(frame)

    assert obs.lap == 4
    assert obs.total_laps == 8
    assert obs.weather == WeatherCondition.RAIN
    assert obs.wetness_pct == 40.0
    assert not obs.safety_car
    assert obs.driver1.position == 3
    assert obs.driver1.tire == TireCompound.SOFT
    assert obs.driver1.wear_pct == 62.0
    assert obs.driver1.fuel_pct is not None and 73.0 <= obs.driver1.fuel_pct <= 77.0
    assert obs.driver1.mode == PaceMode.BOOST
    assert obs.driver2.position == 7
    assert obs.driver2.tire == TireCompound.MEDIUM
    assert obs.driver2.wear_pct == 35.0
    assert obs.driver2.mode == PaceMode.NORMAL


def test_state_tracker_detects_pit_and_rejects_glitches() -> None:
    tracker = StateTracker(default_total_laps=8)
    tracker.update(
        RaceObservation(
            lap=4,
            total_laps=8,
            driver1=DriverObservation(position=5, tire=TireCompound.SOFT, wear_pct=72.0),
        )
    )
    assert tracker.state.lap == 4
    assert tracker.state.driver1.wear_pct == 72.0

    # Single-frame glitch to lap 1 must be ignored.
    tracker.update(RaceObservation(lap=1, total_laps=8))
    assert tracker.state.lap == 4

    # Pit stop: compound changes to MEDIUM and wear resets to 0%.
    tracker.update(
        RaceObservation(
            lap=5,
            total_laps=8,
            driver1=DriverObservation(position=11, tire=TireCompound.MEDIUM, wear_pct=2.0),
        )
    )
    assert tracker.state.driver1.pit_stops == 1
    assert tracker.state.driver1.last_pit_lap == 5
    assert tracker.state.driver1.tire == TireCompound.MEDIUM
    assert tracker.state.driver1.wear_pct == 2.0


def test_2026_portrait_hud_classifiers() -> None:
    from f1_advisor.vision import classify_pit_queued, estimate_vertical_bar_fill_pct

    # Vertical 3-button stack: active white card in middle third -> NORMAL.
    stack = np.zeros((150, 40, 3), dtype=np.uint8)
    stack[50:100, :] = (245, 245, 245)
    assert classify_pace_mode(stack) == PaceMode.NORMAL

    # Vertical cyan battery bar at 60% height.
    vbar = np.zeros((100, 15, 3), dtype=np.uint8)
    vbar[40:, :] = (240, 210, 40)
    assert estimate_vertical_bar_fill_pct(vbar) == 60.0

    # Bright yellow READY button -> OvertakeState.READY.
    ready = _solid_bgr(20, 225, 245, size=(30, 120))
    assert classify_overtake_state(ready) == OvertakeState.READY

    # Red Cancel Pit Stop vs yellow Pit Stop.
    assert classify_pit_queued(_solid_bgr(20, 20, 220, size=(20, 80))) is True
    assert classify_pit_queued(_solid_bgr(20, 220, 240, size=(20, 80))) is False


def test_find_window_prefers_owner_over_terminal_title(monkeypatch) -> None:
    from f1_advisor import capture

    fake_windows = [
        capture.WindowBounds(0, 0, 1200, 800, "Terminal", 'uv run f1-advisor --window "iPhone Mirroring"', 1),
        capture.WindowBounds(1111, 107, 347, 763, "iPhone Mirroring", "", 2),
    ]
    monkeypatch.setattr(capture, "list_windows", lambda _q=None: fake_windows)
    found = capture.find_window("iPhone Mirroring")
    assert found.owner == "iPhone Mirroring"
    assert found.window_id == 2


def test_cli_headless_end_to_end(tmp_path) -> None:
    import cv2

    from f1_advisor.cli import main

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "LAP 3/8", (280, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    img_path = tmp_path / "race.png"
    cv2.imwrite(str(img_path), frame)
    assert main(["run", "--source", str(img_path), "--track", "bahrain", "--headless"]) == 0
    assert (
        main(
            [
                "pre-race",
                "--track",
                "mexico",
                "--d1",
                "S:2-3:71.0",
                "M:3-4:72.0",
                "H:4-5:73.2",
                "--d2",
                "S:2-3:71.3",
                "M:3-4:72.2",
                "H:4-5:73.4",
            ]
        )
        == 0
    )



def test_late_first_compound_does_not_count_as_a_pit():
    from f1_advisor.state import DriverObservation, RaceObservation, StateTracker, TireCompound

    tracker = StateTracker()
    tracker.update(RaceObservation(lap=1, driver1=DriverObservation(wear_pct=60.0)))
    hard = RaceObservation(lap=1, driver1=DriverObservation(tire=TireCompound.HARD))
    tracker.update(hard)
    driver = tracker.update(hard).driver1

    assert driver.tire == TireCompound.HARD
    assert driver.pit_stops == 0
    assert driver.wear_pct == 60.0


def test_noisy_wear_bar_and_queued_stop_cannot_confirm_fresh_tires():
    tracker = StateTracker()

    def read(wear, queued=False, bar=False):
        driver = DriverObservation(lap=3, tire=TireCompound.MEDIUM, wear_pct=wear,
                                   pit_queued=queued, wear_from_bar=bar)
        return tracker.update(RaceObservation(lap=3, driver1=driver)).driver1

    read(90)
    read(9.1, queued=True, bar=True)
    read(11, queued=True)
    read(8, bar=True)
    assert read(7, bar=True).pit_stops == 0
    assert read(1).pit_stops == 0
    assert read(2).pit_stops == 1


def test_queued_same_compound_stop_can_be_confirmed_by_stable_wear_bar():
    tracker = StateTracker()

    def read(lap, wear, queued):
        driver = DriverObservation(position=6, lap=lap, tire=TireCompound.HARD,
                                   wear_pct=wear, fuel_pct=50, pit_queued=queued, wear_from_bar=True)
        return tracker.update(RaceObservation(lap=lap, driver2=driver)).driver2

    read(4, 90, True)
    assert read(4, 91, True).pit_exit_pending
    read(4, 94, False)
    assert read(5, 4.6, False).pit_stops == 0
    assert read(5, 4.6, False).pit_exit_pending
    done = read(5, 4.6, False)
    assert (done.pit_stops, done.wear_pct, done.pit_exit_pending) == (1, 4.6, False)
    assert read(5, 4.6, False).pit_stops == 1


def test_live_voice_calls_wet_pit_and_confirms_queue_once(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from f1_advisor import cli

    def observation(queued=False, tire=TireCompound.MEDIUM, wear=35):
        driver = DriverObservation(position=6, lap=3, tire=tire,
                                   wear_pct=wear, fuel_pct=50, pit_queued=queued)
        return RaceObservation(lap=3, total_laps=6, weather=WeatherCondition.RAIN,
                               wetness_pct=35, driver1=driver)

    samples = [observation(), observation(), observation(),
               observation(True), observation(True), observation(True),
               observation(tire=TireCompound.WET, wear=2),
               observation(tire=TireCompound.WET, wear=3),
               observation(tire=TireCompound.WET, wear=4)]
    reader = iter(samples)
    overlay = Mock()
    overlay.run_loop.side_effect = lambda step, **_: [step() for _ in samples]
    monkeypatch.setattr(cli, "AdvisorOverlay", Mock(return_value=overlay))
    monkeypatch.setattr(cli.WindowCaptureSource, "grab", Mock())
    monkeypatch.setattr(cli.HUDReader, "read_frame", lambda *_a, **_kw: next(reader))
    speech = Mock()
    monkeypatch.setattr(cli.subprocess, "Popen", speech)

    assert cli.main(["run", "--track", "spa", "--race-log", str(tmp_path / "race.jsonl")]) == 0
    assert [call.args[0][-1] for call in speech.call_args_list] == [
        "Left, box this lap for wet tires.",
        "Left pit queued.",
        "Left, wet tires fitted.",
    ]


def test_current_rain_and_track_wetness_are_separate():
    reader = HUDReader(ROIConfig({"weather": [0, 0, 1, 1]}), lambda _: "Light Rain 24°℃ 1%")
    frame = _solid_bgr(0, 0, 0)
    observed = reader.read_frame(frame)
    assert observed.rain_reported is True
    assert observed.weather == WeatherCondition.DRY
    assert observed.wetness_pct == 1
    assert observed.temperature_c == 24
    assert classify_weather(frame, "Cloudy 31%") == (WeatherCondition.RAIN, 31)


def test_weather_projection_requires_a_sustained_rise():
    rising = [(t, 5 + 0.75 * t) for t in range(12)]
    assert round(estimate_time_to_wet(rising), 1) == 15.7
    assert estimate_time_to_wet([(t, 30 - 0.75 * t) for t in range(12)]) is None
    assert estimate_time_to_wet([(t, 23 if t == 11 else 5) for t in range(12)]) is None


def test_wear_rate_uses_completed_laps_and_resets_on_a_pit():
    tracker = StateTracker()

    def observe(lap, wear, tire=TireCompound.HARD):
        driver = DriverObservation(lap=lap, tire=tire, wear_pct=wear)
        return tracker.update(RaceObservation(lap=lap, driver1=driver)).driver1

    assert observe(2, 15).wear_per_lap_pct is None
    assert observe(3, 35).wear_per_lap_pct is None
    assert observe(4, 60).wear_per_lap_pct == 25
    assert observe(4, 0, TireCompound.SOFT).wear_per_lap_pct is None


def test_confirmed_temperature_change_invalidates_old_wear_rate():
    tracker = StateTracker()
    tracker.update(RaceObservation(lap=2, temperature_c=24))
    state = tracker.update(RaceObservation(lap=2, temperature_c=24))
    state.driver1.wear_per_lap_pct = 24
    assert tracker.update(RaceObservation(lap=2, temperature_c=29)).driver1.wear_per_lap_pct == 24
    new_state = tracker.update(RaceObservation(lap=2, temperature_c=29))
    assert new_state.temperature_c == 29
    assert new_state.driver1.wear_per_lap_pct is None
    for _ in range(2):
        assert tracker.update(RaceObservation(lap=2, temperature_c=2)).temperature_c == 29


def test_live_voice_previews_a_planned_pit_two_laps_ahead(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from f1_advisor import cli
    from f1_advisor.strategy import DriverAdvice, RaceAdvice

    laps = iter((2, 2, 3, 3, 4, 4))

    def read(*_args, **_kwargs):
        lap = next(laps)
        driver = DriverObservation(position=6, lap=lap, tire=TireCompound.MEDIUM,
                                   wear_pct=30, fuel_pct=50)
        return RaceObservation(lap=lap, total_laps=6, driver1=driver)

    def advise(_advisor, state):
        left = DriverAdvice("D1", state.lap, PaceMode.NORMAL, False, state.lap == 4,
                            TireCompound.HARD, 4, "")
        right = DriverAdvice("D2", state.lap, PaceMode.UNKNOWN, False, False, None, None, "")
        return RaceAdvice(state.lap, 6, "D1", left, right)

    overlay = Mock()
    overlay.run_loop.side_effect = lambda step, **_: [step() for _ in range(6)]
    monkeypatch.setattr(cli, "AdvisorOverlay", Mock(return_value=overlay))
    monkeypatch.setattr(cli.WindowCaptureSource, "grab", Mock())
    monkeypatch.setattr(cli.HUDReader, "read_frame", read)
    monkeypatch.setattr(cli.StrategyAdvisor, "advise", advise)
    speech = Mock()
    monkeypatch.setattr(cli.subprocess, "Popen", speech)

    assert cli.main(["run", "--track", "spa", "--race-log", str(tmp_path / "race.jsonl")]) == 0
    assert [call.args[0][-1] for call in speech.call_args_list] == [
        "Left, plan to box lap 4 for hard tires.",
        "Left, box next lap for hard tires.",
        "Left, box this lap for hard tires.",
    ]


def test_live_voice_does_not_repeat_pit_when_the_dry_plan_shifts(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from f1_advisor import cli
    from f1_advisor.strategy import DriverAdvice, RaceAdvice

    sequence = [
        (1, 3, TireCompound.HARD), (1, 3, TireCompound.HARD),
        (2, 4, TireCompound.MEDIUM), (2, 4, TireCompound.MEDIUM),
        (3, 3, TireCompound.HARD), (3, 3, TireCompound.MEDIUM),
        (4, 4, TireCompound.SOFT),
    ]
    entries = iter(sequence)
    target = compound = None

    def read(*_args, **_kwargs):
        nonlocal target, compound
        lap, target, compound = next(entries)
        driver = DriverObservation(position=6, lap=lap, tire=TireCompound.MEDIUM,
                                   wear_pct=30, fuel_pct=50)
        return RaceObservation(lap=lap, total_laps=6, weather=WeatherCondition.DRY, driver1=driver)

    def advise(_advisor, state):
        left = DriverAdvice("D1", state.lap, PaceMode.NORMAL, False, state.lap == target,
                            compound, target, "")
        right = DriverAdvice("D2", state.lap, PaceMode.UNKNOWN, False, False, None, None, "")
        return RaceAdvice(state.lap, 6, "D1", left, right)

    overlay = Mock()
    overlay.run_loop.side_effect = lambda step, **_: [step() for _ in sequence]
    monkeypatch.setattr(cli, "AdvisorOverlay", Mock(return_value=overlay))
    monkeypatch.setattr(cli.WindowCaptureSource, "grab", Mock())
    monkeypatch.setattr(cli.HUDReader, "read_frame", read)
    monkeypatch.setattr(cli.StrategyAdvisor, "advise", advise)
    speech = Mock()
    monkeypatch.setattr(cli.subprocess, "Popen", speech)

    assert cli.main(["run", "--track", "spa", "--race-log", str(tmp_path / "race.jsonl")]) == 0
    assert [call.args[0][-1] for call in speech.call_args_list] == [
        "Left, plan to box lap 3 for hard tires.",
        "Left, box this lap for hard tires.",
    ]


def test_next_weather_icon_classification() -> None:
    blue = _solid_bgr(255, 255, 255)
    blue[10:30, 10:30] = (200, 80, 20)
    assert classify_next_weather_icon(blue)[0] is True
    ratio = classify_next_weather_icon(blue)[1]
    assert ratio > 0.06
    assert classify_next_weather_icon(_solid_bgr(255, 255, 255))[0] is False
    assert classify_next_weather_icon(_solid_bgr(10, 10, 10)) == (None, 0.0)


def test_tracker_carries_countdown_and_expires_stale_reads() -> None:
    tracker = StateTracker()
    def obs(countdown, rain=None):
        return RaceObservation(lap=2, weather_countdown_s=countdown, next_weather_rain=rain)
    state = tracker.update(obs(30, True), captured_s=100.0)
    assert state.weather_change_in_s == 30 and state.next_weather_rain is True
    state = tracker.update(obs(None), captured_s=104.0)
    assert state.weather_change_in_s == 26 and state.next_weather_rain is True
    state = tracker.update(obs(None), captured_s=106.0)
    assert state.weather_change_in_s is None and state.next_weather_rain is None


def _hold_obs(lap, tire, wear=30.0):
    from f1_advisor.state import DriverObservation, RaceObservation
    return RaceObservation(lap=lap, driver1=DriverObservation(
        position=3, lap=lap, tire=tire, wear_pct=wear, fuel_pct=60.0))


def test_held_tire_keeps_card_readable_through_unknown_reads():
    from f1_advisor.state import StateTracker, TireCompound
    tracker = StateTracker(default_total_laps=8)
    tracker.update(_hold_obs(2, TireCompound.SOFT), captured_s=0.0)
    obs = _hold_obs(2, TireCompound.UNKNOWN)
    drv = tracker.update(obs, captured_s=10.0).driver1
    assert drv.tire_held and drv.tire == TireCompound.SOFT
    assert not obs.driver1.readable() and obs.driver1.readable(tire_held=drv.tire_held)
    assert not tracker.update(obs, captured_s=11.0).driver2.tire_held
    assert not tracker.update(_hold_obs(2, TireCompound.SOFT), captured_s=12.0).driver1.tire_held


def test_held_tire_released_after_pit_stop():
    from f1_advisor.state import StateTracker, TireCompound
    tracker = StateTracker(default_total_laps=8)
    tracker.update(_hold_obs(3, TireCompound.SOFT, 60.0), captured_s=0.0)
    drv = None
    for i in range(4):
        drv = tracker.update(_hold_obs(4, TireCompound.UNKNOWN, 5.0), captured_s=10.0 + i).driver1
    assert drv.pit_stops == 1
    assert not drv.tire_held


def test_held_tire_expires_after_90_seconds():
    from f1_advisor.state import StateTracker, TireCompound
    tracker = StateTracker(default_total_laps=8)
    tracker.update(_hold_obs(2, TireCompound.SOFT), captured_s=0.0)
    assert tracker.update(_hold_obs(2, TireCompound.UNKNOWN), captured_s=90.0).driver1.tire_held
    assert not tracker.update(_hold_obs(2, TireCompound.UNKNOWN), captured_s=91.0).driver1.tire_held


def test_orange_red_badge_is_soft_and_yellow_white_unchanged():
    import cv2
    def hsv_crop(h, s, v):
        px = np.uint8([[[h, s, v]]])
        return np.repeat(np.repeat(cv2.cvtColor(px, cv2.COLOR_HSV2BGR), 40, 0), 40, 1)
    assert classify_tire_compound(hsv_crop(13, 200, 230)) == TireCompound.SOFT
    assert classify_tire_compound(hsv_crop(5, 80, 200)) == TireCompound.SOFT
    assert classify_tire_compound(hsv_crop(27, 220, 235)) == TireCompound.MEDIUM
    assert classify_tire_compound(_solid_bgr(235, 235, 235)) == TireCompound.HARD
    mixed = hsv_crop(27, 220, 235).copy()
    mixed[:, :8] = hsv_crop(13, 200, 230)[:, :8]
    assert classify_tire_compound(mixed) == TireCompound.MEDIUM
