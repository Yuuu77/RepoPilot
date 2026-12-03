from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum

from .units import celsius


@dataclass(frozen=True)
class SensorRow:
    sensor_id: str
    count: int
    mean_celsius: float


def summarize_sensors(rows: Iterable[Mapping[str, str]]) -> list[SensorRow]:
    samples: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("quality", "").strip().casefold() == "skip":
            continue
        try:
            sensor = row["sensor_id"].strip()
            temperature = celsius(row["temperature"], row["unit"])
        except (KeyError, ValueError) as error:
            raise ValueError("invalid accepted sensor row") from error
        if not sensor:
            raise ValueError("sensor id is required")
        samples[sensor].append(temperature)
    return [SensorRow(sensor, len(values), fsum(values) / len(values))
            for sensor, values in sorted(samples.items())]
