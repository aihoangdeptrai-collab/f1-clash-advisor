"""Summarize captured F1 Clash race telemetry."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def race_log_directory() -> Path:
    return Path.home() / "Library" / "Logs" / "F1 Clash Advisor"


def read_races(path: Path) -> list[list[dict]]:
    races = []
    race = []
    with path.open(encoding="utf-8") as log:
        if json.loads(next(log, "{}")).get("source") != "live":
            raise ValueError("Lap timing requires a live race log.")
        for line in log:
            if not line.endswith("\n"):
                break  # The live writer can still be appending the last sample.
            sample = json.loads(line)
            observed = sample.get("observed", {})
            if sample.get("new_setup") and race:
                races.append(race)
                race = []
            if not (sample.get("track") and observed.get("lap") and "captured_s" in sample):
                continue
            if race:
                previous = race[-1]
                restarted = (observed["lap"] == 1 and previous["observed"]["lap"] > 1
                             and sample["captured_s"] - previous["captured_s"] > 8)
                if restarted or sample["track"] != previous["track"]:
                    races.append(race)
                    race = []
            race.append(sample)
    if race:
        races.append(race)
    return races


def lap_estimates(race: list[dict], driver: str) -> list[dict]:
    samples = [(row["captured_s"], row["observed"][driver]) for row in race
               if row["observed"].get(driver, {}).get("lap") is not None]
    crossings = {}
    for i in range(1, len(samples) - 1):
        now, card = samples[i]
        before, previous = samples[i - 1]
        lap = card["lap"]
        if (lap != previous["lap"] + 1 or now - before > 3
                or not any(candidate["lap"] == lap for _, candidate in samples[i + 1:i + 3])):
            continue
        crossings.setdefault(lap, (before, now))

    estimates = []
    for lap, (before, now) in sorted(crossings.items()):
        if lap + 1 not in crossings:
            continue
        next_before, next_now = crossings[lap + 1]
        if next_before <= now or any(
            card["lap"] != lap for stamp, card in samples if now <= stamp <= next_before
        ):
            continue
        within = [card for stamp, card in samples if now <= stamp <= next_before]
        modes = Counter(card["mode"] for card in within if card.get("mode") not in (None, "UNKNOWN"))
        tires = Counter(card["tire"] for card in within if card.get("tire") not in (None, "UNKNOWN"))
        weather = Counter(row["observed"].get("weather") for row in race
                          if now <= row["captured_s"] <= next_before)
        wear = [card["wear_pct"] for card in within if card.get("wear_pct") is not None]
        estimates.append({
            "lap": lap,
            "seconds": (next_before + next_now - before - now) / 2,
            "uncertainty": (now - before + next_now - next_before) / 2,
            "tire": tires.most_common(1)[0][0] if tires else "Unknown",
            "modes": modes,
            "pit_queued": any(card.get("pit_queued") is True for card in within),
            "overtake_samples": sum(card.get("overtake") == "ACTIVE" for card in within),
            "sample_count": len(within),
            "wear_delta": wear[-1] - wear[0] if len(wear) >= 3 else None,
            "starting_wear": wear[0] if wear else None,
            "compound_count": len(tires),
            "weather": next(iter(weather)) if len(weather) == 1 else None,
        })
    return estimates


def format_calibration(paths: list[Path]) -> str:
    """Summarize observations with explicit coverage and per-mode sample counts."""
    fields = ("position", "lap", "tire", "wear_pct", "fuel_pct", "mode", "pit_queued", "overtake")
    coverage = defaultdict(Counter)
    counts = Counter()
    groups = defaultdict(list)
    for path in paths:
        try:
            races = read_races(path)
        except (OSError, ValueError):
            continue
        for race in races:
            track = race[0]["track"]
            for driver in ("driver1", "driver2"):
                for row in race:
                    card = row["observed"].get(driver, {})
                    counts[track, driver] += 1
                    for field in fields:
                        coverage[track, driver][field] += card.get(field) not in (None, "UNKNOWN")
                for lap in lap_estimates(race, driver):
                    modes = lap["modes"]
                    if (lap["lap"] == 1 or lap["pit_queued"] or lap["overtake_samples"]
                            or lap["compound_count"] != 1 or lap["starting_wear"] is None
                            or lap["starting_wear"] >= 65 or lap["uncertainty"] > 2.5
                            or lap["weather"] in (None, "UNKNOWN")
                            or modes.total() / lap["sample_count"] < .8):
                        continue
                    mode = next(iter(modes)) if len(modes) == 1 else "MIXED"
                    groups[track, lap["weather"], lap["tire"], mode].append(lap)
    lines = ["HUD field availability (unlabelled samples, so these are coverage rates)."]
    for (track, driver), total in sorted(counts.items()):
        rates = ", ".join(f"{field} {coverage[track, driver][field] / total:.0%}" for field in fields)
        lines.append(f"{track} {driver} ({total} frames) — {rates}")
    lines.append("\nTimed low-wear laps by track, compound and mode (medians).")
    for (track, weather, tire, mode), laps in sorted(groups.items()):
        seconds = median(lap["seconds"] for lap in laps)
        wear = [v for lap in laps if (v := lap["wear_delta"]) is not None and v >= 0]
        wear_text = f"; {median(wear):.1f} pp wear across sampled portion (n={len(wear)})" if wear else ""
        lines.append(f"{track} {weather} {tire} {mode} — {seconds:.1f} s (n={len(laps)}){wear_text}")
    lines.append("Pit-lane transit and crew time require separate timing markers; no fitted values written.")
    return "\n".join(lines)


def format_report(path: Path, races: list[list[dict]], race_count: int) -> str:
    lines = [f"Log {path}", "Estimated lap times from HUD crossings. Pace counts are samples."]
    for race in races[-race_count:]:
        first = race[0]
        lines.extend(("", f"{first['track']} — {first.get('captured_at_utc', 'time unavailable')}"))
        temperatures = [row["tracked"]["temperature_c"] for row in race
                        if row.get("tracked", {}).get("temperature_c") is not None]
        if temperatures:
            lines.append(f"  HUD temperature {min(temperatures):g}–{max(temperatures):g} °C")
        for row in race:
            for pit in row.get("completed_pits", []):
                side = "Left" if pit["driver"] == "driver1" else "Right"
                lines.append(f"  {side} stop {pit['stop']} · lap {pit['lap']} · {pit['tire'].lower()} fitted")
        for side, driver in (("Left", "driver1"), ("Right", "driver2")):
            laps = lap_estimates(race, driver)
            lines.append(f"  {side}" if laps else f"  {side} — no complete timed laps")
            for lap in laps:
                modes = ", ".join(f"{label} {lap['modes'][key]}" for key, label in (
                    ("BOOST", "full throttle"), ("NORMAL", "normal"), ("CONSERVE", "charging")
                ) if lap["modes"][key])
                extras = []
                if lap["pit_queued"]:
                    extras.append("pit queued")
                if lap["overtake_samples"]:
                    extras.append(f"Overtake active {lap['overtake_samples']} samples")
                detail = " · ".join(filter(None, [lap["tire"].lower(), modes, *extras]))
                lines.append(f"    L{lap['lap']}  {lap['seconds']:.1f} ± {lap['uncertainty']:.1f} s  {detail}")
    return "\n".join(lines)
