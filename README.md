# F1 Clash Strategy Advisor (iOS -> macOS)

Real-time screen-reader and strategy advisor for **F1 Clash** mirrored from iOS to macOS (via **QuickTime Player** or **iPhone Mirroring**).

## Setup

1. Mirror your iPhone to your Mac:
   - **QuickTime Player** (USB): `File -> New Movie Recording`, click the dropdown next to Record, and pick your iPhone.
   - **iPhone Mirroring** (macOS Sequoia+): Open the iPhone Mirroring app.
2. Grant **Screen Recording** permission to your terminal/editor in `System Settings -> Privacy & Security -> Screen Recording`.
3. Install dependencies:
   ```bash
   uv sync
   ```

## Usage

### 1. Calibrate HUD Regions (First-Time Setup)
Take a screenshot of an active F1 Clash race (or point directly at your mirrored window) and adjust the HUD bounding boxes:
```bash
uv run f1-advisor calibrate --window "QuickTime Player"
# or from a recorded image/video:
uv run f1-advisor calibrate --source path/to/race_screenshot.png
```

### 2. Pre-Race Stint & Starting Compound Planner
Compute the fastest staggered 1-stop/2-stop plan from your drivers' pre-race tire cards:
```bash
uv run f1-advisor pre-race --track mexico --d1 S:2-3:71.0 M:3-4:72.0 H:4-5:73.2 --d2 S:2-3:71.3 M:3-4:72.2 H:4-5:73.4
```

If your crew’s average service time is known, pass `--crew-stop-sec` to
`pre-race` or `run` to use it for estimated same-lap queueing. If you have
measured the net pit-lane transit loss separately, also pass
`--pit-transit-sec`. The transit override applies to every circuit in that run.

Run `uv run f1-advisor calibration-report` to summarize raw HUD field coverage
and observed lap and wear samples by track, compound, and pace mode. The
report uses saved live logs. Coverage measures how often a field was read.
Accuracy requires checking the values against labelled frames.

### 3. Run Live Advisor Overlay
```bash
uv run f1-advisor run
# If you open the advisor after the start, give it the known track:
uv run f1-advisor run --track baku
# or against a recorded race video for offline testing:
uv run f1-advisor run --source path/to/race.mp4 --track baku --headless
```

Leave QuickTime's **Movie Recording** preview open with your iPhone selected. Open the advisor before the starting-tire screen when using automatic circuit detection. Keep the game in Manual and follow the calls on your phone. The initial plan assumes the displayed starting conditions persist.

The overlay bundles Titillium Web under the [SIL Open Font License](config/fonts/OFL.txt).
Menlo keeps timing figures aligned. If a licensed Formula 1 typeface is already
installed on the Mac, the overlay can use it for pit headlines.
Meter transitions and pit cues follow macOS Reduce Motion.

Live runs save one local JSONL log per advisor launch in
`~/Library/Logs/F1 Clash Advisor/`. Each sample includes capture timestamps,
observed HUD data, tracked race state, and any advice or starting-tire plan.
Estimate each driver's lap crossing between the last sample of the old lap and
the first sample of the new lap. Logs contain no images or video. Use
`--no-race-log` to disable logging or `--race-log PATH` to select a new file.
Replay logs use processing timestamps, which do not measure race time.
With the live overlay focused, press **1** or **2** when the left driver
enters a corner or straight, and **3** or **4** for the right driver.
Press **5** or **6** to mark Overtake activation for the left or right driver.
These manual markers share the HUD samples' monotonic clock, so sort or join by
timestamp when analyzing the log. They do not send any input to the game.

The live overlay speaks starting tires and pit calls through the Mac. Use
`--mute` for silent operation. Wet-tire calls require two consecutive
readings of current rain. The top clock is logged for forecast analysis,
but unverified forecast icons do not trigger pit calls.

After the race, run `uv run f1-advisor report` for up to two recent races.
It lists lap estimates and uncertainty for each driver, the observed tire,
pace samples, pit queue sightings and detected Overtake. It leaves out laps
with missing or conflicting crossing reads. Use `--log PATH` for an older log.

### 4. Run Tests
```bash
uv run pytest
```

## Disclaimer

Unofficial fan project. Not affiliated with or endorsed by Hutch Games, Formula 1, FOM or Pirelli. "F1" and related marks belong to their owners. The overlay's visual style is inspired by F1 TV broadcast graphics; it uses the open-source Titillium Web font (SIL OFL, see `config/fonts/OFL.txt`).

F1 Clash's terms of service restrict monitoring the game with automated tools. Use this at your own risk; it may put your game account at risk.

The HUD design mockup is in `docs/hud-mockup.html`.
