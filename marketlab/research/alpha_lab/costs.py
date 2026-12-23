'Illustrative user-configurable fees and order-book costs for a paper research scenario.'
from __future__ import annotations

from dataclasses import dataclass, field

from marketlab.labs_execution import TAKER_FEE_BP, round_trip

@dataclass
class CostModel:
    venue: str = "synthetic"
    notional: float = 10_000.0
    impact_bp: float = 2.0          # per side, used when no book summary is given
    fee_bp: float | None = None     # override the venue's taker fee
    books: dict = field(default_factory=dict)   # symbol -> labs_execution.summarize(...) output

    def round_trip_bp(self, symbol: str) -> float:
        fee = TAKER_FEE_BP.get(self.venue, 5.0) if self.fee_bp is None else self.fee_bp
        book = self.books.get(symbol)
        if book:
            rt = round_trip(book, self.venue, self.notional, fee)
            if rt.get("available"):
                return float(rt["round_trip_bp"])
        return 2.0 * (fee + self.impact_bp)

    def describe(self) -> dict:
        fee = TAKER_FEE_BP.get(self.venue, 5.0) if self.fee_bp is None else self.fee_bp
        return {"venue": self.venue, "notional": self.notional, "taker_fee_bp": fee,
                "impact_bp_per_side": self.impact_bp, "book_summaries": sorted(self.books)}

    @classmethod
    def from_spec(cls, spec: dict | None) -> "CostModel":
        spec = dict(spec or {})
        return cls(**{k: v for k, v in spec.items() if k in {"venue", "notional", "impact_bp", "fee_bp"}})
