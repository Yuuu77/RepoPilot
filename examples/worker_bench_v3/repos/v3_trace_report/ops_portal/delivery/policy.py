import json
from pathlib import Path


SCHEDULES = Path(__file__).resolve().parents[2] / "config" / "carrier_schedules.json"


def read_schedule(channel, territory):
    data = json.loads(SCHEDULES.read_text(encoding="utf-8"))
    profiles = data["channels"]
    profile = channel if channel in profiles else data["default_channel"]
    schedule = dict(profiles[profile])
    schedule.update(data["territories"].get(territory, {}))
    return profile, schedule
