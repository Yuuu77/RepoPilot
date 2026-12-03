import json
from pathlib import Path


LIMITS_FILE = Path(__file__).resolve().parents[2] / "config" / "inventory_profiles.json"


def load_limits(cadence, site):
    data = json.loads(LIMITS_FILE.read_text(encoding="utf-8"))
    profiles = data["cadences"]
    profile = cadence if cadence in profiles else data["default_cadence"]
    limits = dict(profiles[profile])
    limits.update(data["sites"].get(site, {}))
    return profile, limits
