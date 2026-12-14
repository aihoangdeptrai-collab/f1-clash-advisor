"""Tests for the F1 Clash race strategy optimizer."""

from __future__ import annotations

from pathlib import Path

from f1_advisor.pre_race import PairedRacePlan, StintPlan, TireOption, enumerate_stint_plans, parse_tire_option_spec, plan_paired_race
from f1_advisor.state import (
    DriverState,
    OvertakeState,
    PaceMode,
    RaceState,
    TireCompound,
    WeatherCondition,
)
from f1_advisor.strategy import StrategyAdvisor, TrackProfile, optimize_pit_plan, recommend_pace_mode


def _tracks() -> dict[str, TrackProfile]:
    return TrackProfile.load_all(
        Path(__file__).resolve().parents[1] / "config" / "tracks.json"
    )


def _bahrain() -> TrackProfile:
    return _tracks()["bahrain"]


def test_fresh_tires_do_not_pit_immediately() -> None:
    advisor = StrategyAdvisor(_bahrain())
    state = RaceState(
        lap=1,
        total_laps=8,
        weather=WeatherCondition.DRY,
        driver1=DriverState("D1", position=6, tire=TireCompound.SOFT, wear_pct=5.0, fuel_pct=100.0),
        driver2=DriverState("D2", position=10, tire=TireCompound.MEDIUM, wear_pct=4.0, fuel_pct=100.0),
    )
    advice = advisor.advise(state)
    assert not advice.driver1.pit_now
    assert not advice.driver2.pit_now
    assert advice.driver1.recommended_mode == PaceMode.NORMAL


def test_critical_wear_triggers_pit_call() -> None:
    advisor = StrategyAdvisor(_bahrain())
    state = RaceState(
        lap=4,
        total_laps=8,
        weather=WeatherCondition.DRY,
        driver1=DriverState("D1", position=3, tire=TireCompound.SOFT, wear_pct=82.0, fuel_pct=65.0),
        driver2=DriverState("D2", position=8, tire=TireCompound.HARD, wear_pct=25.0, fuel_pct=65.0),
    )
    advice = advisor.advise(state)
    assert advice.driver1.pit_now
    assert advice.driver1.next_compound in {TireCompound.SOFT, TireCompound.MEDIUM, TireCompound.HARD}
    assert not advice.driver2.pit_now


def test_rain_forces_switch_from_slicks_to_wets() -> None:
    advisor = StrategyAdvisor(_bahrain())
    state = RaceState(
        lap=3,
        total_laps=8,
        weather=WeatherCondition.RAIN,
        wetness_pct=45.0,
        driver1=DriverState("D1", position=4, tire=TireCompound.SOFT, wear_pct=30.0, fuel_pct=75.0),
        driver2=DriverState("D2", position=9, tire=TireCompound.WET, wear_pct=20.0, fuel_pct=75.0),
    )
    advice = advisor.advise(state)
    assert advice.driver1.pit_now
    assert advice.driver1.next_compound == TireCompound.WET
    assert not advice.driver2.pit_now


def test_double_stack_prevention_defers_second_driver() -> None:
    advisor = StrategyAdvisor(_bahrain())
    state = RaceState(
        lap=4,
        total_laps=8,
        weather=WeatherCondition.HEAVY_RAIN,
        wetness_pct=75.0,
        driver1=DriverState("D1", position=2, tire=TireCompound.SOFT, wear_pct=80.0, fuel_pct=60.0),
        driver2=DriverState("D2", position=7, tire=TireCompound.MEDIUM, wear_pct=50.0, fuel_pct=60.0),
    )
    advice = advisor.advise(state)
    # Exactly one driver should pit this lap; the other is deferred to avoid double-stacking.
    assert advice.driver1.pit_now ^ advice.driver2.pit_now
    assert advice.driver1.pit_now is True
    assert advice.driver2.pit_now is False
    assert "double-stack" in advice.driver2.reason.lower()

    state.driver1.pit_queued = True
    queued_advice = advisor.advise(state)
    assert not queued_advice.driver2.pit_now
    assert queued_advice.driver2.planned_pit_lap == 5

    state.driver2.wear_pct = 98.0
    urgent_advice = advisor.advise(state)
    assert urgent_advice.driver2.pit_now


def test_wet_to_dry_waits_for_confirmed_dry_surface_and_remaining_time():
    advisor = StrategyAdvisor(_bahrain())
    state = RaceState(lap=3, total_laps=8, weather=WeatherCondition.DRY, wetness_pct=4.0,
                      driver1=DriverState("D1", lap=3, tire=TireCompound.WET, wear_pct=15.0),
                      driver2=DriverState("D2", live_card_readable=False))
    pending = advisor.advise(state).driver1
    assert pending.next_compound in (None, TireCompound.WET)
    state.dry_surface_confirmed = True
    dry = advisor.advise(state).driver1
    assert dry.pit_now and dry.next_compound in (TireCompound.SOFT, TireCompound.MEDIUM, TireCompound.HARD)
    state.lap = state.driver1.lap = 8
    assert not advisor.advise(state).driver1.pit_now


def test_overtake_can_be_available_while_charging():
    driver = DriverState("D1", position=6, lap=4, tire=TireCompound.HARD, wear_pct=15,
                         fuel_pct=10, overtake=OvertakeState.READY)
    state = RaceState(lap=4, total_laps=6, driver1=driver)
    mode, overtake, _ = recommend_pace_mode(driver, 4, state, _bahrain(), False, None)
    assert mode == PaceMode.CONSERVE and overtake
    state.safety_car = True
    assert not recommend_pace_mode(driver, 4, state, _bahrain(), False, None)[1]


def test_live_replanning_uses_each_drivers_tire_card_times():
    driver = DriverState("D1", tire=TireCompound.HARD, wear_pct=95.0)
    left_cards = (TireOption(TireCompound.MEDIUM, 3, 4, 31.0),
                  TireOption(TireCompound.SOFT, 2, 3, 34.0),
                  TireOption(TireCompound.HARD, 3, 4, 35.0))
    right_cards = (TireOption(TireCompound.MEDIUM, 3, 4, 34.0),
                   TireOption(TireCompound.SOFT, 2, 3, 30.0),
                   TireOption(TireCompound.HARD, 3, 4, 35.0))
    for cards, expected in ((left_cards, TireCompound.MEDIUM), (right_cards, TireCompound.SOFT)):
        pit, compound, *_ = optimize_pit_plan(driver, 4, 6, _bahrain(), WeatherCondition.DRY,
                                             False, tire_cards=cards)
        assert pit and compound == expected

        # A stop at the end of the penultimate lap only buys one fresh lap.
        assert not optimize_pit_plan(driver, 5, 6, _bahrain(), WeatherCondition.DRY,
                                     False, tire_cards=cards)[0]


def test_low_fuel_and_safety_car_force_conserve() -> None:
    advisor = StrategyAdvisor(_bahrain())
    state = RaceState(
        lap=5,
        total_laps=8,
        weather=WeatherCondition.DRY,
        safety_car=True,
        driver1=DriverState("D1", position=5, lap=5, tire=TireCompound.MEDIUM, wear_pct=30.0, fuel_pct=55.0),
        driver2=DriverState("D2", position=6, lap=5, tire=TireCompound.MEDIUM, wear_pct=30.0, fuel_pct=24.0),
    )
    advice = advisor.advise(state)
    assert advice.driver1.recommended_mode == PaceMode.CONSERVE
    assert advice.driver2.recommended_mode == PaceMode.CONSERVE


def test_overtake_combo_and_focus_driver_selection() -> None:
    advisor = StrategyAdvisor(_tracks()["baku"])
    state = RaceState(
        lap=3,
        total_laps=8,
        weather=WeatherCondition.DRY,
        driver1=DriverState(
            "D1",
            position=1,
            lap=3,
            tire=TireCompound.MEDIUM,
            wear_pct=25.0,
            fuel_pct=50.0,
            overtake=OvertakeState.READY,
        ),
        driver2=DriverState(
            "D2",
            position=7,
            lap=3,
            tire=TireCompound.MEDIUM,
            wear_pct=25.0,
            fuel_pct=50.0,
            overtake=OvertakeState.READY,
        ),
    )
    advice = advisor.advise(state)
    # Overtake cannot fire from P1, so D2 gets the Overtake + Full Throttle call and active focus.
    assert advice.driver1.fire_overtake is False
    assert advice.driver2.fire_overtake is True
    assert advice.driver2.recommended_mode == PaceMode.BOOST
    assert advice.focus_driver == "D2"
    assert advice.driver2.is_focus is True


def test_per_driver_lap_handles_lapped_or_trailing_driver() -> None:
    advisor = StrategyAdvisor(_tracks()["mexico"])
    state = RaceState(
        lap=9,
        total_laps=9,
        weather=WeatherCondition.RAIN,
        driver1=DriverState("D1", position=2, lap=9, tire=TireCompound.WET, wear_pct=55.0, fuel_pct=30.0),
        driver2=DriverState("D2", position=14, lap=8, tire=TireCompound.SOFT, wear_pct=82.0, fuel_pct=45.0),
    )
    advice = advisor.advise(state)
    # D2 can still pit on lap 8 and gets the focus over D1's final-lap push.
    assert advice.driver1.pit_now is False
    assert advice.driver1.recommended_mode == PaceMode.NORMAL
    assert advice.driver2.pit_now is True


def test_pre_race_staggered_one_stop_planner_and_series5_tracks() -> None:
    tracks = _tracks()
    for s5_key in ("baku", "spa", "montreal", "mexico"):
        assert tracks[s5_key].series == 5
        assert tracks[s5_key].favored_car_stat == "Power Unit"

    d1_opts = [
        parse_tire_option_spec("S:2-2:33.0"),
        parse_tire_option_spec("M:2-3:33.7"),
        parse_tire_option_spec("H:3-4:34.5"),
    ]
    d2_opts = [
        parse_tire_option_spec("S:2-2:33.1"),
        parse_tire_option_spec("M:2-3:33.8"),
        parse_tire_option_spec("H:3-4:34.6"),
    ]
    plan = plan_paired_race(
        total_laps=5,
        d1_options=d1_opts,
        d2_options=d2_opts,
        pit_loss_sec=19.5,
        weather=WeatherCondition.DRY,
    )
    # Optimal 5-lap pair staggers pit laps (e.g., L2 and L3) to avoid double-stacking.
    assert plan.driver1.stops == 1
    assert plan.driver2.stops == 1
    assert set(plan.driver1.pit_laps).isdisjoint(set(plan.driver2.pit_laps))
    assert plan.stacking_penalty_sec == 0.0


def test_start_plan_stays_with_the_driver_until_the_planned_pit() -> None:
    advisor = StrategyAdvisor(_tracks()["montreal"])
    stint = StintPlan(((TireCompound.HARD, 4), (TireCompound.SOFT, 4)), 1, (4,), 320.0)
    advisor.starting_plan = PairedRacePlan(stint, stint, 4.0)
    advisor.starting_weather = WeatherCondition.DRY
    state = RaceState(
        lap=3, total_laps=8,
        driver1=DriverState("D1", lap=3, tire=TireCompound.HARD, wear_pct=25),
        driver2=DriverState("D2", lap=3, tire=TireCompound.HARD, wear_pct=25),
    )
    assert advisor.advise(state).driver1.planned_pit_lap == 4
    state.lap = state.driver1.lap = state.driver2.lap = 4
    assert advisor.advise(state).driver1.pit_now
    assert advisor.advise(state).driver1.next_compound == TireCompound.SOFT
    state.driver1.lap = 5
    state.driver1.pit_stops = 1
    state.driver1.tire = TireCompound.SOFT
    state.driver1.wear_pct = 4
    assert advisor.advise(state).driver1.planned_pit_lap is None


def test_series5_start_plan_replans_when_observed_wear_cannot_reach_the_stop() -> None:
    for key in ("mexico", "baku", "spa", "montreal"):
        advisor = StrategyAdvisor(_tracks()[key])
        stint = StintPlan(((TireCompound.MEDIUM, 5), (TireCompound.HARD, 4)), 1, (5,), 300.0)
        advisor.starting_plan = PairedRacePlan(stint, stint, 4.0)
        advisor.starting_weather = WeatherCondition.DRY
        state = RaceState(
            lap=2, total_laps=9,
            driver1=DriverState("D1", lap=2, tire=TireCompound.MEDIUM, wear_pct=30,
                                wear_per_lap_pct=15.0),
            driver2=DriverState("D2", lap=2, tire=TireCompound.MEDIUM, wear_pct=30,
                                wear_per_lap_pct=30.0),
        )
        advice = advisor.advise(state)
        # 30% + 3 laps x 15% = 75%: the plan holds.
        assert advice.driver1.reason.endswith("Starting-tire plan: pit on Lap 5 for HARD"), key
        # 30% + 3 laps x 30% = 120%: the plan must be recalculated.
        assert "Starting-tire plan" not in advice.driver2.reason, key


def test_displayed_life_range_does_not_exclude_a_short_final_stint() -> None:
    options = [parse_tire_option_spec("S:2-2:30"), parse_tire_option_spec("M:3-3:32")]
    plans = enumerate_stint_plans(4, options, 10)
    assert any(plan.stints == ((TireCompound.MEDIUM, 3), (TireCompound.SOFT, 1)) for plan in plans)


def test_unreadable_driver_does_not_take_focus_or_get_a_pit_call() -> None:
    advisor = StrategyAdvisor(_tracks()["montreal"])
    state = RaceState(
        lap=3, total_laps=8,
        driver1=DriverState("D1", lap=3, position=2, wear_pct=98, live_card_readable=False),
        driver2=DriverState("D2", lap=3, position=18, wear_pct=25),
    )
    advice = advisor.advise(state)
    assert advice.focus_driver == "D2"
    assert advice.driver1.recommended_mode == PaceMode.UNKNOWN
    assert not advice.driver1.pit_now


def _weather_state(tire, wear, weather, change_in, next_rain) -> RaceState:
    return RaceState(
        lap=4,
        total_laps=8,
        weather=weather,
        weather_change_in_s=change_in,
        next_weather_rain=next_rain,
        driver1=DriverState("D1", position=3, tire=tire, wear_pct=wear, fuel_pct=65.0),
        driver2=DriverState("D2", position=8, tire=TireCompound.HARD, wear_pct=25.0, fuel_pct=65.0),
    )


def test_hold_wets_when_weather_change_is_imminent() -> None:
    for next_rain in (True, None):
        state = _weather_state(TireCompound.WET, 10.0, WeatherCondition.DRY, 8, next_rain)
        state.dry_surface_confirmed = True
        state.weather_change_in_s = None
        assert StrategyAdvisor(_bahrain()).advise(state).driver1.pit_now  # baseline: pit to slicks
        state.weather_change_in_s = 8
        advice = StrategyAdvisor(_bahrain()).advise(state).driver1
        assert not advice.pit_now and advice.next_compound is None
        assert advice.reason.endswith("Hold wets: weather change in 8s may bring rain")


def test_slick_stop_before_forecast_rain_switches_to_wet() -> None:
    advice = StrategyAdvisor(_bahrain()).advise(
        _weather_state(TireCompound.SOFT, 82.0, WeatherCondition.DRY, 12, True)).driver1
    assert advice.pit_now and advice.next_compound == TireCompound.WET
    assert advice.reason == "Rain forecast in 12s -> pit for WET"


def test_slick_stop_with_unknown_forecast_keeps_call_and_warns() -> None:
    advice = StrategyAdvisor(_bahrain()).advise(
        _weather_state(TireCompound.SOFT, 82.0, WeatherCondition.DRY, 12, None)).driver1
    assert advice.pit_now and advice.next_compound != TireCompound.WET
    assert advice.reason.endswith(" (weather change in 12s; check forecast)")


def test_weather_rules_do_not_apply_with_distant_or_unknown_countdown() -> None:
    for change_in in (60, None):
        advice = StrategyAdvisor(_bahrain()).advise(
            _weather_state(TireCompound.SOFT, 82.0, WeatherCondition.DRY, change_in, True)).driver1
        assert advice.pit_now and advice.next_compound != TireCompound.WET
        assert "weather change" not in advice.reason and "Rain forecast" not in advice.reason
