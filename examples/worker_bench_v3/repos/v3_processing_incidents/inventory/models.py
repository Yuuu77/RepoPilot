from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Lot:
    lot_id: str
    sku: str
    quantity: int
    available_on: date
    expires_on: date


@dataclass(frozen=True)
class Line:
    sku: str
    quantity: int

    def __post_init__(self):
        if self.quantity <= 0:
            raise ValueError("Order quantity must be positive.")


@dataclass(frozen=True)
class Order:
    order_ref: str
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class Allocation:
    lot_id: str
    quantity: int


@dataclass(frozen=True)
class Reservation:
    order_ref: str
    accepted: bool
    allocations: tuple[Allocation, ...] = ()
