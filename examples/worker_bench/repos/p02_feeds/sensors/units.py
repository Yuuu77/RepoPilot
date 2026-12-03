from math import isfinite


def celsius(value: str, unit: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError("temperature must be finite")
    unit = unit.strip().casefold()
    if unit == "c":
        return number
    if unit == "f":
        return (number - 32) * 9 / 5
    raise ValueError("unknown temperature unit")
