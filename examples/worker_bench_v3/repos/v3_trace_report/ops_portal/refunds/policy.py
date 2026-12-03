import json
from pathlib import Path


POLICY_FILE = Path(__file__).resolve().parents[2] / "config" / "return_matrix.json"


def get_policy(sale_kind, segment):
    data = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    profiles = data["sale_kinds"]
    profile = sale_kind if sale_kind in profiles else data["fallback"]
    policy = dict(profiles[profile])
    if segment in data["customer_segments"]:
        policy.update(data["customer_segments"][segment])
    return profile, policy
