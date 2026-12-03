from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    row_id: str
    updated_at: int
    deleted: bool = False

    @property
    def key(self) -> tuple[int, str]:
        return self.updated_at, self.row_id


@dataclass(frozen=True)
class Page:
    rows: tuple[Row, ...]
    next_cursor: str | None = None
