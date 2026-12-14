"""Race state models and temporal smoothing for noisy OCR frames."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from statistics import median


class TireCompound(str, Enum):
    SOFT = "SOFT"
    MEDIUM = "MEDIUM"
    HARD = "HARD"
    INTER = "INTER"
    WET = "WET"
    UNKNOWN = "UNKNOWN"

    @property
    def is_wet_weather(self) -> bool:
        return self in {TireCompound.INTER, TireCompound.WET}


class PaceMode(str, Enum):
    BOOST = "BOOST"
    NORMAL = "NORMAL"
    CONSERVE = "CONSERVE"
    UNKNOWN = "UNKNOWN"

    @property
    def clash_label(self) -> str:
        return {
            PaceMode.BOOST: "FULL THROTTLE",
            PaceMode.NORMAL: "NORMAL",
            PaceMode.CONSERVE: "CHARGING",
            PaceMode.UNKNOWN: "UNKNOWN",
        }[self]


class OvertakeState(str, Enum):
    UNAVAILABLE = "UNAVAILABLE"
    READY = "READY"
    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"


class WeatherCondition(str, Enum):
    DRY = "DRY"
    DAMP = "DAMP"
    RAIN = "RAIN"
    HEAVY_RAIN = "HEAVY_RAIN"
    UNKNOWN = "UNKNOWN"


@dataclass
class DriverObservation:
    """Single-frame raw observation for one driver."""

    position: int | None = None
    lap: int | None = None
    tire: TireCompound = TireCompound.UNKNOWN
    wear_pct: float | None = None
    fuel_pct: float | None = None
    mode: PaceMode = PaceMode.UNKNOWN
    overtake: OvertakeState = OvertakeState.UNKNOWN
    pit_queued: bool | None = None
    wear_from_bar: bool = False

    def readable(self, tire_held: bool = False) -> bool:
        return (
            self.position is not None and self.lap is not None and self.wear_pct is not None
            and self.fuel_pct is not None and (tire_held or self.tire != TireCompound.UNKNOWN)
        )


@dataclass
class RaceObservation:
    """Single-frame raw observation extracted from the HUD."""

    lap: int | None = None
    total_laps: int | None = None
    weather: WeatherCondition = WeatherCondition.UNKNOWN
    wetness_pct: float | None = None
    safety_car: bool = False
    weather_countdown_s: int | None = None
    next_weather_rain: bool | None = None
    next_icon_blue_ratio: float | None = None
    rain_reported: bool | None = None
    temperature_c: float | None = None
    driver1: DriverObservation = field(default_factory=DriverObservation)
    driver2: DriverObservation = field(default_factory=DriverObservation)


@dataclass
class DriverState:
    """Smoothed and validated state for one driver."""

    name: str
    position: int = 12
    lap: int | None = None
    tire: TireCompound = TireCompound.SOFT
    wear_pct: float = 0.0
    fuel_pct: float = 100.0
    mode: PaceMode = PaceMode.NORMAL
    overtake: OvertakeState = OvertakeState.UNAVAILABLE
    pit_queued: bool = False
    pit_stops: int = 0
    last_pit_lap: int | None = None
    live_card_readable: bool = True
    wear_per_lap_pct: float | None = None
    pit_exit_pending: bool = False
    tire_held: bool = False


@dataclass
class RaceState:
    """Smoothed and validated state for the whole race."""

    lap: int = 1
    total_laps: int = 8
    weather: WeatherCondition = WeatherCondition.DRY
    wetness_pct: float = 0.0
    safety_car: bool = False
    temperature_c: float | None = None
    dry_surface_confirmed: bool = False
    driver1: DriverState = field(default_factory=lambda: DriverState(name="D1"))
    driver2: DriverState = field(default_factory=lambda: DriverState(name="D2"))
    frames_processed: int = 0
    estimated_dry_in_s: float | None = None
    weather_change_in_s: float | None = None
    next_weather_rain: bool | None = None


class StateTracker:
    """Smooths per-frame OCR observations and detects pit stops / lap resets."""

    TIRE_HOLD_MAX_S = 90.0

    def __init__(self, default_total_laps: int = 8) -> None:
        self.state = RaceState(total_laps=default_total_laps)
        self._has_lap_lock = False
        self._pending_lap_reset_frames = 0
        self._driver_lap_jumps: dict[str, int] = {}
        self._pending_pit_frames = {"D1": 0, "D2": 0}
        self._fresh_tire_frames = {"D1": 0, "D2": 0}
        self._pending_tire: dict[str, tuple[TireCompound, int]] = {}
        self._tire_seeded: set[str] = set()
        self._last_tire_read_s: dict[str, float] = {}
        self._now_s = 0.0
        self._wear_anchor: dict[str, tuple[int, float]] = {}
        self._temperature_candidate: float | None = None
        self._temperature_reads = 0
        self._dry_surface_reads = 0
        self._countdown_read: tuple[float, int] | None = None
        self._forecast_read: tuple[float, bool] | None = None
        self._drying_samples: deque[tuple[float, float]] = deque()
        self._wear_reference_temperature: float | None = None
        self._queued_reads = {"D1": 0, "D2": 0}
        self._queued_pit_laps: dict[str, int] = {}
        self._pit_exit_reads = {"D1": 0, "D2": 0}

    def update(self, obs: RaceObservation, *, captured_s: float | None = None) -> RaceState:
        # Ignore pre-race / menu frames when no race HUD controls are detected yet.
        if (
            obs.lap is None
            and obs.driver1.mode == PaceMode.UNKNOWN
            and obs.driver2.mode == PaceMode.UNKNOWN
        ):
            return self.state

        self.state.frames_processed += 1

        if obs.total_laps is not None and 2 <= obs.total_laps <= 30:
            self.state.total_laps = obs.total_laps

        leader_lap = obs.lap
        if leader_lap is None:
            drv_laps = [l for l in (obs.driver1.lap, obs.driver2.lap) if l is not None]
            if drv_laps:
                leader_lap = max(drv_laps)

        if leader_lap is not None and 1 <= leader_lap <= self.state.total_laps:
            if not self._has_lap_lock or (
                leader_lap >= self.state.lap and leader_lap - self.state.lap <= 2
            ):
                self.state.lap = leader_lap
                self._has_lap_lock = True
                self._pending_lap_reset_frames = 0
            elif leader_lap == 1 and self.state.lap > 2:
                # Require two consecutive Lap 1 reads before resetting a race.
                self._pending_lap_reset_frames += 1
                if self._pending_lap_reset_frames >= 2:
                    self._reset_for_new_race()
            else:
                self._pending_lap_reset_frames = 0

        if obs.weather != WeatherCondition.UNKNOWN:
            self.state.weather = obs.weather

        if obs.wetness_pct is not None and 0.0 <= obs.wetness_pct <= 100.0:
            self.state.wetness_pct = obs.wetness_pct
            if obs.weather == WeatherCondition.UNKNOWN:
                self.state.weather = weather_from_wetness(obs.wetness_pct)

        self._update_weather_forecast(obs, captured_s)

        dry_read = obs.wetness_pct is not None and 0 <= obs.wetness_pct < 5 and obs.rain_reported is not True
        self._dry_surface_reads = self._dry_surface_reads + 1 if dry_read else 0
        self.state.dry_surface_confirmed = self._dry_surface_reads >= 3
        self._update_drying_estimate(obs, captured_s)

        temperature = obs.temperature_c
        self._temperature_reads = (self._temperature_reads + 1 if temperature == self._temperature_candidate
                                   else 1) if temperature is not None else 0
        previous_temperature = self.state.temperature_c
        large_temperature_jump = (temperature is not None and previous_temperature is not None
                                  and abs(temperature - previous_temperature) >= 10)
        if temperature is not None and self._temperature_reads >= (4 if large_temperature_jump else 2):
            self.state.temperature_c = temperature
            reference = self._wear_reference_temperature
            if reference is None or abs(temperature - reference) >= 3:
                self._wear_reference_temperature = temperature
                if reference is not None:
                    self._wear_anchor.clear()
                    self.state.driver1.wear_per_lap_pct = None
                    self.state.driver2.wear_per_lap_pct = None
        self._temperature_candidate = temperature
        self.state.safety_car = obs.safety_car
        self._now_s = captured_s if captured_s is not None else float(self.state.frames_processed)
        self._update_driver(self.state.driver1, obs.driver1)
        self._update_driver(self.state.driver2, obs.driver2)
        return self.state

    def _reset_for_new_race(self) -> None:
        total = self.state.total_laps
        self.state = RaceState(total_laps=total, frames_processed=self.state.frames_processed)
        self._pending_lap_reset_frames = 0
        self._driver_lap_jumps.clear()
        self._pending_pit_frames = {"D1": 0, "D2": 0}
        self._fresh_tire_frames = {"D1": 0, "D2": 0}
        self._pending_tire.clear()
        self._tire_seeded.clear()
        self._last_tire_read_s.clear()
        self._wear_anchor.clear()
        self._temperature_candidate = None
        self._temperature_reads = 0
        self._dry_surface_reads = 0
        self._drying_samples.clear()
        self._wear_reference_temperature = None
        self._queued_pit_laps.clear()
        self._queued_reads = {"D1": 0, "D2": 0}
        self._pit_exit_reads = {"D1": 0, "D2": 0}
        self._countdown_read = None
        self._forecast_read = None

    def _update_weather_forecast(self, obs: RaceObservation, captured_s: float | None) -> None:
        """Carry the countdown/forecast; a countdown unread for >5 s is stale and dropped."""
        now = captured_s if captured_s is not None else float(self.state.frames_processed)
        if obs.weather_countdown_s is not None:
            self._countdown_read = (now, obs.weather_countdown_s)
        if obs.next_weather_rain is not None:
            self._forecast_read = (now, obs.next_weather_rain)
        read = self._countdown_read
        if read is None or now - read[0] > 5:
            self._countdown_read = None
            self.state.weather_change_in_s = None
        else:
            self.state.weather_change_in_s = max(0.0, read[1] - (now - read[0]))
        forecast = self._forecast_read
        if forecast is None or now - forecast[0] > 5:
            self._forecast_read = None
        self.state.next_weather_rain = forecast[1] if self._forecast_read else None

    def _update_drying_estimate(self, obs: RaceObservation, captured_s: float | None) -> None:
        self.state.estimated_dry_in_s = None
        samples = self._drying_samples
        wetness = obs.wetness_pct
        if (captured_s is None or obs.rain_reported is not False
                or wetness is None or not 0 <= wetness <= 100):
            samples.clear()
            return
        if samples and not 0 < captured_s - samples[-1][0] <= 5:
            samples.clear()
        samples.append((captured_s, wetness))
        while captured_s - samples[0][0] > 18:
            samples.popleft()
        if len(samples) < 6 or captured_s - samples[0][0] < 8:
            return
        rows = list(samples)
        chunk = len(rows) // 3
        points = [(median(t for t, _ in group), median(w for _, w in group))
                  for group in (rows[:chunk], rows[chunk:2 * chunk], rows[2 * chunk:])]
        first, middle, last = points
        rates = [(a[1] - b[1]) / (b[0] - a[0]) for a, b in ((first, middle), (middle, last))]
        if min(rates) >= 0.15 and max(rates) <= min(rates) * 2.5:
            self.state.estimated_dry_in_s = max(0.0, (last[1] - 4.0) / median(rates) - (captured_s - last[0]))

    def _update_driver(self, drv: DriverState, obs: DriverObservation) -> None:
        previous_lap = drv.lap
        previous_stint = (drv.pit_stops, drv.tire)
        if obs.position is not None and 1 <= obs.position <= 30:
            drv.position = obs.position

        if obs.lap is not None and 1 <= obs.lap <= min(self.state.total_laps, self.state.lap + 1):
            pending_jump = self._driver_lap_jumps.pop(drv.name, None)
            if drv.lap is None or obs.lap in (drv.lap, drv.lap + 1):
                drv.lap = obs.lap
            elif obs.lap == drv.lap + 2:
                if pending_jump == obs.lap:
                    drv.lap = obs.lap
                else:
                    self._driver_lap_jumps[drv.name] = obs.lap
        else:
            self._driver_lap_jumps.pop(drv.name, None)
            if obs.lap is None and drv.lap is not None and drv.lap < self.state.lap - 1:
                # Keep fallback within 1 lap of the race leader counter.
                drv.lap = max(1, self.state.lap - 1)

        if obs.tire != TireCompound.UNKNOWN and drv.name not in self._tire_seeded:
            # The first readable compound establishes the driver's current tires.
            drv.tire = obs.tire
            self._tire_seeded.add(drv.name)
        compound_changed = (
            obs.tire != TireCompound.UNKNOWN and obs.tire != drv.tire
        )
        confirmed_fresh = False
        pit_lap = drv.lap if obs.lap == drv.lap and drv.lap is not None else self.state.lap
        slot = drv.name
        queued = obs.pit_queued is True
        self._queued_reads[slot] = self._queued_reads[slot] + 1 if queued else 0
        if self._queued_reads[slot] == 2:
            self._queued_pit_laps[slot] = pit_lap
            self._pit_exit_reads[slot] = 0
        if slot in self._queued_pit_laps and obs.readable() and obs.pit_queued is False:
            self._pit_exit_reads[slot] += 1
            if self._pit_exit_reads[slot] > 18 or pit_lap > self._queued_pit_laps[slot] + 1:
                self._queued_pit_laps.pop(slot)
        drv.pit_exit_pending = slot in self._queued_pit_laps
        if obs.wear_pct is not None and 0.0 <= obs.wear_pct <= 100.0:
            is_fresh_reset = drv.wear_pct >= 35.0 and obs.wear_pct <= 20.0
            if is_fresh_reset:
                bar_can_confirm = (drv.pit_exit_pending and obs.readable()
                                   and obs.pit_queued is False and obs.wear_pct <= 12.0)
                if ((not obs.wear_from_bar or bar_can_confirm) and not queued
                        and drv.last_pit_lap != pit_lap):
                    self._fresh_tire_frames[drv.name] += 1
                    confirmed_fresh = (
                        self._fresh_tire_frames[slot] >= (3 if obs.wear_from_bar else 2)
                        or (compound_changed and not obs.wear_from_bar)
                    )
                    if confirmed_fresh:
                        drv.pit_stops += 1
                        drv.last_pit_lap = pit_lap
                        drv.wear_pct = obs.wear_pct
                        self._pending_pit_frames[drv.name] = 0
                        self._fresh_tire_frames[drv.name] = 0
                        self._queued_pit_laps.pop(slot, None)
                        drv.pit_exit_pending = False
                else:
                    self._fresh_tire_frames[drv.name] = 0
            elif obs.wear_pct >= drv.wear_pct - 5.0:
                # Normal wear progression (allow slight OCR jitter).
                drv.wear_pct = max(drv.wear_pct, obs.wear_pct) if obs.wear_pct >= drv.wear_pct else obs.wear_pct
                self._pending_pit_frames[drv.name] = 0
            else:
                # Moderate sudden drop without compound change: wait for confirmation.
                self._pending_pit_frames[drv.name] += 1
                if self._pending_pit_frames[drv.name] >= 3:
                    drv.wear_pct = obs.wear_pct
                    self._pending_pit_frames[drv.name] = 0
            if not is_fresh_reset:
                self._fresh_tire_frames[drv.name] = 0
        else:
            self._fresh_tire_frames[drv.name] = 0

        if obs.tire != TireCompound.UNKNOWN:
            if not compound_changed:
                self._pending_tire.pop(drv.name, None)
            else:
                prev_comp, count = self._pending_tire.get(drv.name, (obs.tire, 0))
                count = count + 1 if prev_comp == obs.tire else 1
                self._pending_tire[drv.name] = (obs.tire, count)
                # Confirm compound switches across 2 frames (or immediately on fresh pit reset).
                if count >= 2 or confirmed_fresh:
                    drv.tire = obs.tire
                    self._pending_tire.pop(drv.name, None)

        # Hold the last confident tire through UNKNOWN reads (<= HOLD_MAX_S, reset on a pit stop).
        if confirmed_fresh:
            self._last_tire_read_s.pop(slot, None)
        if obs.tire != TireCompound.UNKNOWN:
            self._last_tire_read_s[slot] = self._now_s
            drv.tire_held = False
        else:
            last = self._last_tire_read_s.get(slot)
            drv.tire_held = last is not None and self._now_s - last <= self.TIRE_HOLD_MAX_S

        if obs.fuel_pct is not None and 0.0 <= obs.fuel_pct <= 100.0:
            drv.fuel_pct = obs.fuel_pct

        if obs.mode != PaceMode.UNKNOWN:
            drv.mode = obs.mode

        if obs.overtake != OvertakeState.UNKNOWN:
            drv.overtake = obs.overtake

        if obs.pit_queued is not None:
            drv.pit_queued = obs.pit_queued

        if (drv.pit_stops, drv.tire) != previous_stint or self.state.safety_car:
            self._wear_anchor.pop(drv.name, None)
            drv.wear_per_lap_pct = None
            return
        if (obs.lap is None or obs.lap != drv.lap or obs.wear_pct is None
                or abs(obs.wear_pct - drv.wear_pct) > 5.0 or obs.lap == previous_lap):
            return
        anchor = self._wear_anchor.get(drv.name)
        if anchor is not None and obs.lap == anchor[0] + 1:
            wear_delta = drv.wear_pct - anchor[1]
            if 2.0 <= wear_delta <= 70.0:
                previous_rate = drv.wear_per_lap_pct
                drv.wear_per_lap_pct = wear_delta if previous_rate is None else (
                    previous_rate + wear_delta
                ) / 2
        if previous_lap is not None or (obs.lap == 1 and drv.wear_pct <= 5.0):
            self._wear_anchor[drv.name] = (obs.lap, drv.wear_pct)


def weather_from_wetness(wetness_pct: float) -> WeatherCondition:
    if wetness_pct >= 60.0:
        return WeatherCondition.HEAVY_RAIN
    if wetness_pct >= 25.0:
        return WeatherCondition.RAIN
    if wetness_pct >= 5.0:
        return WeatherCondition.DAMP
    return WeatherCondition.DRY


def estimate_time_to_wet(samples: list[tuple[float, float]]) -> float | None:
    """Estimate seconds to the planner's wet threshold from a sustained rise."""
    if len(samples) < 9 or samples[-1][0] - samples[0][0] < 6:
        return None
    size = len(samples) // 3
    chunks = (samples[:size], samples[size:2 * size], samples[2 * size:])
    points = [(median(t for t, _ in chunk), median(w for _, w in chunk)) for chunk in chunks]
    rises = [((w2 - w1) / (t2 - t1)) for (t1, w1), (t2, w2) in zip(points, points[1:])
             if t2 > t1]
    if len(rises) != 2 or min(rises) < 0.15 or max(rises) > min(rises) * 2.5:
        return None
    latest_time, _ = samples[-1]
    midpoint_time, midpoint_wetness = points[-1]
    return max(0.0, (25.0 - midpoint_wetness) / median(rises) - (latest_time - midpoint_time))
