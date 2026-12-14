"""F1 Clash race strategy optimizer (pit timing, compound choice, Overtake combo, and focus calls)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from .pre_race import PairedRacePlan, StintPlan, TireOption

from .state import (
    DriverState,
    OvertakeState,
    PaceMode,
    RaceState,
    TireCompound,
    WeatherCondition,
)


@dataclass(frozen=True)
class TrackProfile:
    """Circuit parameters used by the stint/pit optimizer."""

    name: str
    laps: int
    pit_loss_sec: float
    base_lap_sec: float
    overtake_difficulty: float
    wear_multiplier: float
    series: int = 0
    favored_car_stat: str = "Power Unit"
    favored_driver_stat: str = "Tyre Management"
    strategy_note: str = ""
    aliases: tuple[str, ...] = ()
    compare_two_stops: bool = False
    hard_stretch_sec: float = 0.0
    pit_strategy_margin_sec: float = 0.0

    @property
    def modeled_pit_loss_sec(self) -> float:
        return self.pit_loss_sec + self.pit_strategy_margin_sec

    @classmethod
    def load_all(cls, path: str | Path) -> dict[str, TrackProfile]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {
            key: cls(
                name=val["name"],
                laps=int(val["laps"]),
                pit_loss_sec=float(val["pit_loss_sec"]),
                base_lap_sec=float(val["base_lap_sec"]),
                overtake_difficulty=float(val["overtake_difficulty"]),
                wear_multiplier=float(val["wear_multiplier"]),
                series=int(val.get("series", 0)),
                favored_car_stat=str(val.get("favored_car_stat", "Power Unit")),
                favored_driver_stat=str(val.get("favored_driver_stat", "Tyre Management")),
                strategy_note=str(val.get("strategy_note", "")),
                aliases=tuple(val.get("aliases", ())),
                compare_two_stops=bool(val.get("compare_two_stops", False)),
                hard_stretch_sec=float(val.get("hard_stretch_sec", 0.0)),
                pit_strategy_margin_sec=float(val.get("pit_strategy_margin_sec", 0.0)),
            )
            for key, val in raw.items()
        }


@dataclass(frozen=True)
class CompoundSpec:
    pace_delta_sec: float
    base_wear_per_lap: float


COMPOUND_SPECS: dict[TireCompound, CompoundSpec] = {
    TireCompound.SOFT: CompoundSpec(pace_delta_sec=-1.4, base_wear_per_lap=23.5),
    TireCompound.MEDIUM: CompoundSpec(pace_delta_sec=0.0, base_wear_per_lap=15.0),
    TireCompound.HARD: CompoundSpec(pace_delta_sec=1.1, base_wear_per_lap=10.0),
    TireCompound.INTER: CompoundSpec(pace_delta_sec=0.8, base_wear_per_lap=16.0),
    TireCompound.WET: CompoundSpec(pace_delta_sec=1.4, base_wear_per_lap=13.5),
    TireCompound.UNKNOWN: CompoundSpec(pace_delta_sec=0.0, base_wear_per_lap=15.0),
}

DRY_COMPOUNDS = (TireCompound.SOFT, TireCompound.MEDIUM, TireCompound.HARD)


@dataclass(frozen=True)
class DriverAdvice:
    driver_name: str
    driver_lap: int
    recommended_mode: PaceMode
    fire_overtake: bool
    pit_now: bool
    next_compound: TireCompound | None
    planned_pit_lap: int | None
    reason: str
    is_focus: bool = False
    urgency_score: float = 0.0
    stretch_stint: bool = False
    holding_for_slicks: bool = False


@dataclass(frozen=True)
class RaceAdvice:
    lap: int
    total_laps: int
    focus_driver: str
    driver1: DriverAdvice
    driver2: DriverAdvice


def valid_compounds_for_weather(weather: WeatherCondition) -> tuple[TireCompound, ...]:
    if weather in (WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN):
        return (TireCompound.WET,)
    if weather == WeatherCondition.DAMP:
        return (*DRY_COMPOUNDS, TireCompound.WET)
    return DRY_COMPOUNDS


def weather_mismatch_penalty(compound: TireCompound, weather: WeatherCondition) -> float:
    """Extra seconds lost per lap when tire compound doesn't match track wetness."""
    if weather in (WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN):
        return 0.0 if compound == TireCompound.WET else (9.5 if weather == WeatherCondition.HEAVY_RAIN else 6.5)
    if weather == WeatherCondition.DAMP:
        if compound == TireCompound.SOFT:
            return 1.2
        if compound == TireCompound.WET:
            return 2.0
        return 1.8
    # DRY
    if compound == TireCompound.WET:
        return 6.5
    if compound == TireCompound.INTER:
        return 3.8
    return 0.0


def simulate_stint_time(
    compound: TireCompound,
    start_wear_pct: float,
    laps: int,
    track: TrackProfile,
    weather: WeatherCondition,
    *,
    observed_wear_per_lap: float | None = None,
    tire_card: TireOption | None = None,
) -> tuple[float, float]:
    """Simulate total time (seconds) and ending wear (%) over `laps` on `compound`."""
    spec = COMPOUND_SPECS.get(compound, COMPOUND_SPECS[TireCompound.MEDIUM])
    wear = start_wear_pct
    total_time = 0.0
    wear_step = spec.base_wear_per_lap * track.wear_multiplier
    base_lap = track.base_lap_sec + spec.pace_delta_sec
    if tire_card is not None:
        base_lap = tire_card.est_lap_sec
        wear_step = 100 / tire_card.max_laps
    mismatch = weather_mismatch_penalty(compound, weather)

    if weather == WeatherCondition.DRY and compound.is_wet_weather:
        wear_step *= 1.45
    if observed_wear_per_lap is not None:
        wear_step = observed_wear_per_lap

    for _ in range(laps):
        deg_penalty = 0.025 * wear
        cliff_penalty = 0.0
        if wear >= 80.0:
            cliff_penalty = 3.5 + 0.35 * (wear - 80.0)
        total_time += (
            base_lap
            + deg_penalty
            + cliff_penalty
            + mismatch
        )
        wear = min(100.0, wear + wear_step)

    return total_time, wear


def optimize_pit_plan(
    driver: DriverState,
    current_lap: int,
    total_laps: int,
    track: TrackProfile,
    weather: WeatherCondition,
    safety_car: bool,
    tire_cards: tuple[TireOption, ...] = (),
) -> tuple[bool, TireCompound | None, int | None, str]:
    """Return (pit_now, next_compound, planned_pit_lap, reason) using DP over remaining laps."""
    remaining_laps = max(1, total_laps - current_lap + 1)
    effective_pit_loss = track.modeled_pit_loss_sec * (0.58 if safety_car else 1.0)
    candidates = valid_compounds_for_weather(weather)
    cards = {option.compound: option for option in tire_cards}

    def simulate(compound: TireCompound, wear: float, laps: int, observed_rate=None):
        return simulate_stint_time(
            compound, wear, laps, track, weather, observed_wear_per_lap=observed_rate,
            tire_card=cards.get(compound),
        )

    @lru_cache(maxsize=None)
    def best_fresh_finish(laps_left: int) -> tuple[float, TireCompound]:
        best_time = float("inf")
        best_next = candidates[0]

        for comp in candidates:
            t_no_stop, _ = simulate(comp, 0.0, laps_left)
            if t_no_stop < best_time:
                best_time = t_no_stop
                best_next = comp

            for k in range(1, laps_left):
                t_first, _ = simulate(comp, 0.0, k)
                t_rest, _ = best_fresh_finish(laps_left - k)
                total = t_first + effective_pit_loss + t_rest
                if total < best_time:
                    best_time = total
                    best_next = comp

        return best_time, best_next

    # Option A: Stay out on current tires (either to end or pit after k laps).
    planned_future_pit_lap: int | None = None
    planned_future_comp: TireCompound | None = None

    t_stay_end, end_wear = simulate(driver.tire, driver.wear_pct, remaining_laps, driver.wear_per_lap_pct)
    best_stay_time = t_stay_end

    for k in range(2, remaining_laps):
        t_cur, _ = simulate(driver.tire, driver.wear_pct, k, driver.wear_per_lap_pct)
        best_after_time = float("inf")
        best_after_comp = candidates[0]
        for next_comp in candidates:
            t_next, _ = simulate(next_comp, 0.0, remaining_laps - k)
            if t_next < best_after_time:
                best_after_time = t_next
                best_after_comp = next_comp
        if remaining_laps - k >= 4:
            t_dp, first_compound = best_fresh_finish(remaining_laps - k)
            if t_dp < best_after_time:
                best_after_time = t_dp
                best_after_comp = first_compound

        total_k = t_cur + effective_pit_loss + best_after_time
        if total_k < best_stay_time:
            best_stay_time = total_k
            planned_future_pit_lap = current_lap + k - 1
            planned_future_comp = best_after_comp

    # Option B: Pit THIS lap onto the optimal fresh compound (not on final lap).
    best_pit_now_time = float("inf")
    best_pit_now_comp: TireCompound | None = None
    if remaining_laps > 1:
        # The car finishes this lap on its current tires before the stop.
        current_time, _ = simulate(driver.tire, driver.wear_pct, 1, driver.wear_per_lap_pct)
        fresh_time, best_pit_now_comp = best_fresh_finish(remaining_laps - 1)
        best_pit_now_time = current_time + effective_pit_loss + fresh_time

    wrong_weather = weather_mismatch_penalty(driver.tire, weather) >= 3.0
    # Wets on a confirmed-dry track are as wrong as slicks in the rain; do not
    # let a shorter slick stint justify another lap on the wrong tyre.
    needs_wets = wrong_weather and weather in (
        WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN, WeatherCondition.DRY)
    critical_wear = driver.wear_pct >= 76.0 and remaining_laps > 1

    if remaining_laps > 1 and (
        best_pit_now_time + 0.35 < best_stay_time
        or (needs_wets and best_pit_now_comp is not None)
        or (critical_wear and best_pit_now_time <= best_stay_time + 1.0)
    ):
        assert best_pit_now_comp is not None
        if wrong_weather:
            reason = f"Wrong tire for {weather.value} track -> pit for {best_pit_now_comp.value}"
        elif safety_car:
            reason = f"Cheap Safety Car pit -> {best_pit_now_comp.value}"
        else:
            reason = f"Wear {driver.wear_pct:.0f}% -> optimal pit window for {best_pit_now_comp.value}"
        return True, best_pit_now_comp, current_lap, reason

    if planned_future_pit_lap is not None and planned_future_comp is not None:
        return (
            False,
            planned_future_comp,
            planned_future_pit_lap,
            f"Stay out; planned pit Lap {planned_future_pit_lap} -> {planned_future_comp.value}",
        )

    if end_wear >= 82.0:
        return False, None, None, f"1-stop/no-stop to flag (stretch tires, est. {end_wear:.0f}%)"
    return False, None, None, "Run to finish"


_STRETCH_REASON = "CHARGING on straights to stretch tires and avoid extra pit stop"


def recommend_pace_mode(
    driver: DriverState,
    driver_lap: int,
    state: RaceState,
    track: TrackProfile,
    pit_now: bool,
    planned_pit_lap: int | None,
) -> tuple[PaceMode, bool, str]:
    """Recommend (FULL THROTTLE/NORMAL/CHARGING, fire_overtake, reason)."""
    remaining_laps = max(1, state.total_laps - driver_lap + 1)

    if state.safety_car:
        return PaceMode.CONSERVE, False, "Safety Car -> CHARGING to save battery & tires"
    if driver.pit_queued or driver.pit_exit_pending:
        return PaceMode.NORMAL, False, "Keep NORMAL until the tire change is confirmed"

    if driver_lap == 1 and not pit_now:
        return PaceMode.NORMAL, False, "After the opening fight, use NORMAL; push briefly if still alongside"

    # Forecast whether the current stint can reach its planned stop or finish.
    spec = COMPOUND_SPECS.get(driver.tire, COMPOUND_SPECS[TireCompound.MEDIUM])
    laps_to_target = (
        max(1, planned_pit_lap - driver_lap) if planned_pit_lap is not None else remaining_laps
    )
    observed_rate = driver.wear_per_lap_pct
    wear_rate = observed_rate if observed_rate is not None else spec.base_wear_per_lap * track.wear_multiplier
    projected_wear = driver.wear_pct + laps_to_target * wear_rate
    final_lap = driver_lap == state.total_laps
    needs_final_lap_saving = final_lap and observed_rate is not None and projected_wear >= 100.0
    if not pit_now and (needs_final_lap_saving or (
        not final_lap and projected_wear >= 84.0 and driver.wear_pct < 82.0
    )):
        return PaceMode.CONSERVE, False, _STRETCH_REASON

    # Overtake Mode cannot fire on Lap 1 or from P1.
    can_overtake = (
        driver.overtake == OvertakeState.READY
        and driver_lap > 1
        and driver.position > 1
        and not pit_now
        and driver.wear_pct < 100.0
    )
    if can_overtake:
        if driver.fuel_pct < 18.0:
            return PaceMode.CONSERVE, True, "Keep charging; use OVERTAKE if a pass opens on a long straight"
        return (
            PaceMode.BOOST,
            True,
            "When you exit onto a long straight with a pass available, stack FULL THROTTLE + OVERTAKE",
        )

    if final_lap:
        if driver.wear_pct < 88.0 and driver.fuel_pct >= 12.0:
            return PaceMode.BOOST, False, "Final lap push -> FULL THROTTLE through corners to the flag"
        return PaceMode.NORMAL, False, "Final lap -> NORMAL to the flag"

    fuel_per_lap_budget = driver.fuel_pct / remaining_laps
    if driver.fuel_pct < 22.0 or (driver.fuel_pct < 35.0 and fuel_per_lap_budget < 5.5):
        return PaceMode.CONSERVE, False, f"Low battery ({driver.fuel_pct:.0f}%) -> CHARGE on safe straights"

    if pit_now and driver.wear_pct < 85.0 and driver.fuel_pct >= 20.0:
        return PaceMode.BOOST, False, "In-lap push -> FULL THROTTLE before entering pits"

    if (
        driver.last_pit_lap == driver_lap or driver.wear_pct <= 18.0
    ) and driver.fuel_pct >= 35.0:
        return PaceMode.BOOST, False, "Fresh-tire out-lap -> FULL THROTTLE through corners"

    if driver.fuel_pct >= 75.0 and driver.wear_pct <= 60.0:
        return PaceMode.BOOST, False, "High battery & tire margin -> FULL THROTTLE corners, CHARGE clear straights"

    if driver.fuel_pct <= 28.0:
        return PaceMode.CONSERVE, False, "Rebuild battery -> CHARGING on clean straights"

    return PaceMode.NORMAL, False, "NORMAL in clear air (push corners if battling)"


_RAIN_CHANGE_WINDOW_S = 20


class StrategyAdvisor:
    """Computes live race calls for both drivers, avoiding double-stacking and focusing attention."""

    def __init__(self, track: TrackProfile) -> None:
        self.track = track
        self.starting_plan: PairedRacePlan | None = None
        self.starting_weather: WeatherCondition | None = None
        self.starting_tire_cards: tuple[tuple[TireOption, ...], tuple[TireOption, ...]] = ((), ())

    def advise(self, state: RaceState) -> RaceAdvice:
        d1_advice = self._advise_driver(state.driver1, state)
        d2_advice = self._advise_driver(state.driver2, state)

        # A queued teammate still occupies the pit window after their call clears.
        same_lap = d1_advice.driver_lap == d2_advice.driver_lap
        if same_lap and d1_advice.pit_now and state.driver2.live_card_readable and state.driver2.pit_queued:
            if state.driver1.wear_pct < 92:
                d1_advice = _defer_pit(d1_advice, state)
        elif same_lap and d2_advice.pit_now and state.driver1.live_card_readable and state.driver1.pit_queued:
            if state.driver2.wear_pct < 92:
                d2_advice = _defer_pit(d2_advice, state)
        elif d1_advice.pit_now and d2_advice.pit_now:
            if d1_advice.urgency_score >= d2_advice.urgency_score:
                d2_advice = _defer_pit(d2_advice, state)
            else:
                d1_advice = _defer_pit(d1_advice, state)

        # Pick one driver for active micro-management focus.
        focus = "D1" if _focus_priority(d1_advice, state.driver1) >= _focus_priority(d2_advice, state.driver2) else "D2"
        d1_advice = _mark_focus(d1_advice, focus == "D1")
        d2_advice = _mark_focus(d2_advice, focus == "D2")

        return RaceAdvice(
            lap=state.lap,
            total_laps=state.total_laps,
            focus_driver=focus,
            driver1=d1_advice,
            driver2=d2_advice,
        )

    def _advise_driver(self, driver: DriverState, state: RaceState) -> DriverAdvice:
        driver_lap = driver.lap if driver.lap is not None else state.lap
        driver_lap = max(1, min(driver_lap, state.total_laps))
        if not driver.live_card_readable:
            return DriverAdvice(driver.name, driver_lap, PaceMode.UNKNOWN, False,
                                False, None, None, "Waiting for this driver’s card")

        drying_on_wets = (
            driver.tire == TireCompound.WET
            and state.weather in (WeatherCondition.DRY, WeatherCondition.DAMP)
            and not state.dry_surface_confirmed
        )
        planned = None if drying_on_wets else self._starting_stint(driver, state, driver_lap)
        if driver.pit_queued or driver.pit_exit_pending:
            pit_now, next_comp, planned_pit_lap, pit_reason = (
                False,
                None,
                None,
                "Waiting for the current tire change",
            )
        elif planned is not None:
            stop_lap, next_comp = planned
            planned_pit_lap = stop_lap
            pit_now = stop_lap is not None and stop_lap == driver_lap
            pit_reason = (
                f"Starting-tire plan: pit on Lap {stop_lap} for {next_comp.value}"
                if next_comp is not None else "Starting-tire plan: run to the finish"
            )
        else:
            pit_now, next_comp, planned_pit_lap, pit_reason = optimize_pit_plan(
                driver=driver,
                current_lap=driver_lap,
                total_laps=state.total_laps,
                track=self.track,
                weather=WeatherCondition.RAIN if drying_on_wets else state.weather,
                safety_car=state.safety_car,
                tire_cards=(self.starting_tire_cards[0 if driver.name == "D1" else 1]
                            if not drying_on_wets and self._starting_surface_matches(state.weather) else ()),
            )
            if drying_on_wets and not pit_now:
                pit_reason = "Track drying; stay on wets until the surface is confirmed dry"
        if (next_comp is not None and driver.last_pit_lap is not None
                and 0 <= driver_lap - driver.last_pit_lap <= 1 and driver.wear_pct <= 20
                and weather_mismatch_penalty(driver.tire, state.weather) < 3.0):
            pit_now, next_comp, planned_pit_lap = False, None, None
            pit_reason = "Fresh tires fitted; reassess after the out-lap"
        holding_for_slicks = False
        if driver.tire == next_comp == TireCompound.WET and state.estimated_dry_in_s is not None:
            cards = self.starting_tire_cards[0 if driver.name == "D1" else 1]
            wet_card = next((card for card in cards if card.compound == TireCompound.WET), None)
            lap_seconds = wet_card.est_lap_sec if wet_card else self.track.base_lap_sec
            wear_rate = driver.wear_per_lap_pct or (100 / wet_card.max_laps if wet_card else
                        COMPOUND_SPECS[TireCompound.WET].base_wear_per_lap * self.track.wear_multiplier)
            dry_in = state.estimated_dry_in_s
            dry_window_near = dry_in <= min(1.5 * lap_seconds, 55)
            projected_wear = driver.wear_pct + wear_rate * (dry_in + 5) / lap_seconds
            if dry_window_near and projected_wear < 90:
                pit_now, next_comp, planned_pit_lap = False, None, None
                pit_reason = "Stay on current wets; slick window approaching"
                holding_for_slicks = True
        change_in = state.weather_change_in_s
        if change_in is not None and change_in <= _RAIN_CHANGE_WINDOW_S:
            secs = int(round(change_in))
            if (driver.tire == TireCompound.WET and state.weather in (WeatherCondition.DRY, WeatherCondition.DAMP)
                    and state.next_weather_rain is not False
                    and pit_now and next_comp is not None and not next_comp.is_wet_weather):
                pit_now, next_comp, planned_pit_lap = False, None, None
                pit_reason = f"Hold wets: weather change in {secs}s may bring rain"
            elif (driver.tire != TireCompound.WET and pit_now and next_comp is not None
                    and not next_comp.is_wet_weather and not driver.tire.is_wet_weather):
                if state.next_weather_rain is True:
                    next_comp = TireCompound.WET
                    pit_reason = f"Rain forecast in {secs}s -> pit for WET"
                elif state.next_weather_rain is None:
                    pit_reason += f" (weather change in {secs}s; check forecast)"
        mode, fire_overtake, mode_reason = recommend_pace_mode(
            driver=driver,
            driver_lap=driver_lap,
            state=state,
            track=self.track,
            pit_now=pit_now,
            planned_pit_lap=planned_pit_lap,
        )

        urgency = driver.wear_pct + (
            40.0 if weather_mismatch_penalty(driver.tire, state.weather) >= 3.0 else 0.0
        )
        urgency += max(0.0, (25 - driver.position) * 0.25)

        reason = pit_reason if pit_now else f"{mode_reason} | {pit_reason}"
        return DriverAdvice(
            driver_name=driver.name,
            driver_lap=driver_lap,
            recommended_mode=mode,
            fire_overtake=fire_overtake,
            pit_now=pit_now,
            next_compound=next_comp,
            planned_pit_lap=planned_pit_lap,
            reason=reason,
            urgency_score=urgency,
            stretch_stint=mode_reason == _STRETCH_REASON and driver.wear_per_lap_pct is not None,
            holding_for_slicks=holding_for_slicks,
        )

    def _starting_surface_matches(self, weather: WeatherCondition) -> bool:
        wet_weather = (WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN)
        return weather == self.starting_weather or (
            weather in wet_weather and self.starting_weather in wet_weather
        )

    def _starting_stint(self, driver: DriverState, state: RaceState, lap: int):
        if self.starting_plan is None or state.safety_car or not self._starting_surface_matches(state.weather):
            return None
        plan: StintPlan = self.starting_plan.driver1 if driver.name == "D1" else self.starting_plan.driver2
        index = driver.pit_stops
        if not 0 <= index < len(plan.stints) or sum(n for _, n in plan.stints) != state.total_laps:
            return None
        if index and driver.last_pit_lap not in (plan.pit_laps[index - 1], plan.pit_laps[index - 1] + 1):
            return None
        compound, _ = plan.stints[index]
        if driver.tire != compound or driver.wear_pct >= 95.0:
            return None
        target_lap = plan.pit_laps[index] if index < len(plan.pit_laps) else state.total_laps
        # Re-plan on every circuit once observed wear says the stint cannot reach its stop.
        if (driver.wear_per_lap_pct is not None and lap < target_lap
                and driver.wear_pct + (target_lap - lap) * driver.wear_per_lap_pct >= 95.0):
            return None
        if index == len(plan.pit_laps):
            return None if driver.wear_pct >= 80.0 and lap < state.total_laps else (None, None)
        stop_lap = target_lap
        if lap > stop_lap or (driver.wear_pct >= 80.0 and lap < stop_lap):
            return None
        return stop_lap, plan.stints[index + 1][0]


def _focus_priority(advice: DriverAdvice, driver: DriverState) -> float:
    if not driver.live_card_readable:
        return -1.0
    score = 0.0
    if advice.pit_now:
        score += 100.0
    if advice.fire_overtake:
        score += 60.0
    if advice.recommended_mode == PaceMode.BOOST:
        score += 20.0
    score += max(0.0, (25 - driver.position) * 0.5)
    return score


def _mark_focus(advice: DriverAdvice, focused: bool) -> DriverAdvice:
    if not focused and advice.fire_overtake and advice.recommended_mode != PaceMode.BOOST:
        _, _, pit_note = advice.reason.partition(" | ")
        reason = "Keep charging while you manage the other driver"
        if pit_note:
            reason = f"{reason} | {pit_note}"
        return replace(advice, fire_overtake=False, reason=reason)
    if not focused and advice.recommended_mode == PaceMode.BOOST:
        _, _, pit_note = advice.reason.partition(" | ")
        reason = "Hold NORMAL while you manage the other driver"
        if pit_note:
            reason = f"{reason} | {pit_note}"
        return replace(advice, recommended_mode=PaceMode.NORMAL, fire_overtake=False,
                       reason=reason)
    return replace(advice, is_focus=focused)


def _defer_pit(advice: DriverAdvice, state: RaceState) -> DriverAdvice:
    next_lap = min(state.total_laps, advice.driver_lap + 1)
    return DriverAdvice(
        driver_name=advice.driver_name,
        driver_lap=advice.driver_lap,
        recommended_mode=PaceMode.CONSERVE,
        fire_overtake=False,
        pit_now=False,
        next_compound=advice.next_compound,
        planned_pit_lap=next_lap,
        reason=f"Avoid double-stack -> CHARGING 1 lap, pit Lap {next_lap}",
        urgency_score=advice.urgency_score,
    )
