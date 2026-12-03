from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Subscriber:
    email: str
    opted_in: bool
    revision: int


def parse_subscriber(row: Mapping[str, str]) -> Subscriber:
    try:
        local, domain = row["email"].strip().split("@")
        revision = int(row["revision"])
        consent = row["opt_in"].strip().casefold()
    except (KeyError, ValueError) as error:
        raise ValueError("invalid subscriber row") from error
    if (not local or not domain or any(ch.isspace() for ch in local + domain)
            or revision < 0 or consent not in {"yes", "no"}):
        raise ValueError("invalid email, consent or revision")
    email = f"{local}@{domain}".lower()
    return Subscriber(email, consent == "yes", revision)
