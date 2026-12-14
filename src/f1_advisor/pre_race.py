"""Pre-race stint & pit plan calculator using F1 Clash's displayed tire ranges and lap estimates."""

from __future__ import annotations

from dataclasses import dataclass

from .state import TireCompound, WeatherCondition


@dataclass(frozen=True)
class TireOption:
    """One compound's pre-race card stats for a specific driver."""

    compound: TireCompound
    min_laps: int
    max_laps: int
    est_lap_sec: float


@dataclass(frozen=True)
class StintPlan:
    """A full race stint sequence for one driver."""

    stints: tuple[tuple[TireCompound, int], ...]
    stops: int
    pit_laps: tuple[int, ...]
    est_total_sec: float

    def format_short(self) -> str:
        parts = [f"{comp.value[0]}{laps}" for comp, laps in self.stints]
        pit_str = f" (pit L{', L'.join(map(str, self.pit_laps))})" if self.pit_laps else ""
        return f"{self.stops}-stop: {' -> '.join(parts)}{pit_str} ~{self.est_total_sec:.1f}s"


@dataclass(frozen=True)
class PairedRacePlan:
    """Coordinated pre-race plan for Driver 1 and Driver 2 avoiding same-lap pit stacking."""

    driver1: StintPlan
    driver2: StintPlan
    stacking_penalty_sec: float


def parse_tire_option_spec(spec: str) -> TireOption:
    """Parse specs like 'S:2-2:33.5', 'M:2-3:34.2', 'H:3-4:35.0', or 'W:2-3:36.0'."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 3:
        raise ValueError(
            f"Invalid tire spec {spec!r}. Expected '<S|M|H|W>:<min>-<max>:<lap_sec>'."
        )
    code_map = {
        "S": TireCompound.SOFT,
        "SOFT": TireCompound.SOFT,
        "M": TireCompound.MEDIUM,
        "MED": TireCompound.MEDIUM,
        "MEDIUM": TireCompound.MEDIUM,
        "H": TireCompound.HARD,
        "HARD": TireCompound.HARD,
        "W": TireCompound.WET,
        "WET": TireCompound.WET,
    }
    comp = code_map.get(parts[0].upper())
    if comp is None:
        raise ValueError(f"Unknown compound code {parts[0]!r} in {spec!r}.")
    if "-" in parts[1]:
        lo_s, hi_s = parts[1].split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
    else:
        lo = hi = int(parts[1])
    if lo < 1 or hi < lo:
        raise ValueError(f"Invalid lap range {parts[1]!r} in {spec!r}.")
    return TireOption(compound=comp, min_laps=lo, max_laps=hi, est_lap_sec=float(parts[2]))


def enumerate_stint_plans(
    total_laps: int,
    options: list[TireOption],
    pit_loss_sec: float,
    weather: WeatherCondition = WeatherCondition.DRY,
    max_stops: int = 2,
    hard_stretch_sec: float = 0.0,
) -> list[StintPlan]:
    """Generate feasible plans up to the stop limit, sorted by estimated time."""
    allowed = [
        opt
        for opt in options
        if (
            (weather in {WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN} and opt.compound.is_wet_weather)
            or (weather == WeatherCondition.DRY and not opt.compound.is_wet_weather)
            or weather == WeatherCondition.DAMP
        )
    ]
    plans: list[StintPlan] = []

    def _search(
        laps_left: int,
        chosen: list[tuple[TireCompound, int]],
        time_acc: float,
    ) -> None:
        if laps_left == 0:
            stops = max(0, len(chosen) - 1)
            pit_laps: list[int] = []
            running = 0
            for _, stint_len in chosen[:-1]:
                running += stint_len
                pit_laps.append(running)
            plans.append(
                StintPlan(
                    stints=tuple(chosen),
                    stops=stops,
                    pit_laps=tuple(pit_laps),
                    est_total_sec=round(time_acc, 2),
                )
            )
            return

        if len(chosen) > max_stops:
            return

        is_opening_stint = len(chosen) == 0
        for opt in allowed:
            # The displayed lower number describes durability, not a minimum stint.
            for stint_len in range(1, min(opt.max_laps, laps_left) + 1):
                # Stretching to max_laps costs slight end-of-stint wear (~0.45s);
                # keeping within min_laps saves tire cliff risk.
                stretch_penalty = 0.45 if stint_len == opt.max_laps and opt.max_laps > opt.min_laps else 0.0
                if stretch_penalty and opt.compound == TireCompound.HARD:
                    stretch_penalty += hard_stretch_sec
                stop_cost = 0.0 if is_opening_stint else pit_loss_sec
                _search(
                    laps_left - stint_len,
                    chosen + [(opt.compound, stint_len)],
                    time_acc + stop_cost + stint_len * opt.est_lap_sec + stretch_penalty,
                )

    _search(total_laps, [], 0.0)
    # Deduplicate identical stint sequences, keep lowest estimated time.
    best_by_seq: dict[tuple[tuple[TireCompound, int], ...], StintPlan] = {}
    for plan in plans:
        prev = best_by_seq.get(plan.stints)
        if prev is None or plan.est_total_sec < prev.est_total_sec:
            best_by_seq[plan.stints] = plan

    return sorted(best_by_seq.values(), key=lambda p: (p.est_total_sec, p.stops))


def plan_paired_race(
    total_laps: int,
    d1_options: list[TireOption],
    d2_options: list[TireOption],
    pit_loss_sec: float,
    weather: WeatherCondition = WeatherCondition.DRY,
    double_stack_penalty_sec: float = 4.0,
    prefer_one_stop: bool = True,
    hard_stretch_sec: float = 0.0,
) -> PairedRacePlan:
    """Pick the fastest coordinated D1 + D2 pre-race plan, penalizing same-lap pit stacking."""
    d1_plans = enumerate_stint_plans(total_laps, d1_options, pit_loss_sec, weather,
                                   hard_stretch_sec=hard_stretch_sec)
    d2_plans = enumerate_stint_plans(total_laps, d2_options, pit_loss_sec, weather,
                                   hard_stretch_sec=hard_stretch_sec)
    if not prefer_one_stop and not d1_plans:
        d1_plans = enumerate_stint_plans(total_laps, d1_options, pit_loss_sec, weather,
                                       max_stops=3, hard_stretch_sec=hard_stretch_sec)
    if not prefer_one_stop and not d2_plans:
        d2_plans = enumerate_stint_plans(total_laps, d2_options, pit_loss_sec, weather,
                                       max_stops=3, hard_stretch_sec=hard_stretch_sec)
    if not d1_plans or not d2_plans:
        raise ValueError(
            f"No feasible stint plan found for {total_laps} laps with given tire ranges."
        )

    if prefer_one_stop:
        d1_limit = max(1, min(plan.stops for plan in d1_plans))
        d2_limit = max(1, min(plan.stops for plan in d2_plans))
        d1_plans = [plan for plan in d1_plans if plan.stops <= d1_limit]
        d2_plans = [plan for plan in d2_plans if plan.stops <= d2_limit]

    best_pair: PairedRacePlan | None = None
    best_score = float("inf")

    def best_by_window(plans: list[StintPlan]) -> dict[tuple[int, ...], StintPlan]:
        unique = {}
        for plan in plans:
            unique.setdefault(plan.pit_laps, plan)
        return unique

    for p1 in best_by_window(d1_plans).values():
        for p2 in best_by_window(d2_plans).values():
            overlap = set(p1.pit_laps) & set(p2.pit_laps)
            stack_pen = len(overlap) * double_stack_penalty_sec
            score = p1.est_total_sec + p2.est_total_sec + stack_pen
            if score < best_score:
                best_score = score
                best_pair = PairedRacePlan(
                    driver1=p1,
                    driver2=p2,
                    stacking_penalty_sec=stack_pen,
                )

    assert best_pair is not None
    return best_pair
