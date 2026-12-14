"""Decode the race setup screen using the same OCR as the live HUD."""

from dataclasses import dataclass
import re
import unicodedata

from .capture import crop_frame
from .pre_race import TireOption
from .state import TireCompound, WeatherCondition


_COMPOUNDS = (TireCompound.SOFT, TireCompound.MEDIUM, TireCompound.HARD, TireCompound.WET)
_CARD = re.compile(r"LAPS\s*(\d{1,2})\s*[-–. ]\s*(\d{1,2})\s+(\d{2})[.:](\d{2})[.:]?(\d{3})(?!\d)")


@dataclass(frozen=True)
class StartScreen:
    track: str | None
    laps: int | None
    options: tuple[tuple[TireOption, ...], tuple[TireOption, ...]]

    def weather_estimate(self) -> WeatherCondition | None:
        if any(len(driver) != len(_COMPOUNDS) for driver in self.options):
            return None
        wet_fastest = [
            min(driver, key=lambda option: option.est_lap_sec).compound == TireCompound.WET
            for driver in self.options
        ]
        if wet_fastest == [True, True]:
            return WeatherCondition.RAIN
        if wet_fastest == [False, False]:
            return WeatherCondition.DRY
        return None


def _normalized(text: str) -> str:
    return re.sub(r"[^A-Z]", "", unicodedata.normalize("NFKD", text.upper()))

def recognize_circuit(text, profiles):
    names = _normalized(text)
    matches = [
        key for key, profile in profiles.items() if key != "default"
        and any(_normalized(alias) in names for alias in (key, profile.name, *profile.aliases))
    ]
    return matches[0] if len(matches) == 1 else None


def read_start_screen(frame, ocr, profiles, broadcast=False) -> StartScreen | None:
    if broadcast:
        title = (.10, .181, .81, .036)
        name = (.16, .056, .68, .037)
        total = (.05, .119, .13, .056)
        left, right, width, top, step = (.195, .585, .300, .278, .110)
    else:
        title = (.035, .252, .93, .032)
        name = (.095, .098, .74, .028)
        total = (.06, .131, .15, .060)
        left, right, width, top, step = (.155, .637, .300, .332, .0868)

    if "SELECTATYRECOMPOUND" not in _normalized(ocr(crop_frame(frame, title))):
        return None
    circuit = recognize_circuit(ocr(crop_frame(frame, name)), profiles)
    lap_match = re.search(r"(?<!\d)(\d{1,2})(?!\d)", ocr(crop_frame(frame, total)))
    laps = int(lap_match[1]) if lap_match and 2 <= int(lap_match[1]) <= 30 else None
    alternate_ocr = getattr(ocr, "rapid_ocr", None)

    def read_card(crop, compound):
        readers = (ocr, alternate_ocr) if alternate_ocr is not None else (ocr,)
        for reader in readers:
            text = reader(crop).upper()
            text = re.sub(r"LAPS\s*\.?([1-9])([1-9])(?=\s)", r"LAPS \1-\2", text)
            match = _CARD.search(text)
            if match and compound.value in text:
                low, high, minutes, seconds, fraction = map(int, match.groups())
                pace = minutes*60 + seconds + fraction/1000
                if 1 <= low <= high <= 20 and seconds < 60 and pace > 0:
                    return TireOption(compound, low, high, pace)
        return None

    options = []
    for x in (left, right):
        driver = []
        for row, compound in enumerate(_COMPOUNDS):
            option = read_card(crop_frame(frame, (x, top + row*step, width, step*.95)), compound)
            if option is not None:
                driver.append(option)
        options.append(tuple(driver))
    return StartScreen(circuit, laps, (options[0], options[1]))
