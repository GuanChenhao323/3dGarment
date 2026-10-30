"""SewCheck report format (CONVENTIONS.md §5).

Item: {"level", "check", "status", "ids", "value", "threshold", "unit", "message"}
status in pass | warn | fail | skip ; levels T0, T1, T2, T2g, T3, T4, T5.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

LEVELS = ("T0", "T1", "T2", "T2g", "T3", "T4", "T5")
STATUSES = ("pass", "warn", "fail", "skip")


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "tolist"):
        return _clean(x.tolist())
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None if math.isnan(x) else (1e308 if x > 0 else -1e308)
        return round(x, 6)
    return x


@dataclass
class Item:
    level: str
    check: str
    status: str
    ids: Dict[str, Any] = field(default_factory=dict)
    value: Optional[float] = None
    threshold: Optional[float] = None
    unit: str = ""
    message: str = ""

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"unknown level {self.level}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status}")
        if self.value is not None:
            self.value = float(self.value)
        if self.threshold is not None:
            self.threshold = float(self.threshold)

    def to_dict(self) -> Dict[str, Any]:
        return {"level": self.level, "check": self.check, "status": self.status, "ids": _clean(self.ids),
                "value": _clean(self.value), "threshold": _clean(self.threshold), "unit": self.unit,
                "message": self.message}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Item":
        return Item(d["level"], d["check"], d["status"], d.get("ids", {}), d.get("value"), d.get("threshold"),
                    d.get("unit", ""), d.get("message", ""))


@dataclass
class Report:
    pattern: str
    items: List[Item] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------------------------------
    def add(self, *a, **k) -> Item:
        it = a[0] if a and isinstance(a[0], Item) else Item(*a, **k)
        self.items.append(it)
        return it

    def extend(self, items) -> None:
        for it in items:
            self.add(it)

    def by_level(self, level: str) -> List[Item]:
        return [i for i in self.items if i.level == level]

    def by_check(self, check: str) -> List[Item]:
        return [i for i in self.items if i.check == check]

    def failures(self, level: Optional[str] = None) -> List[Item]:
        return [i for i in self.items if i.status == "fail" and (level is None or i.level == level)]

    def warnings(self, level: Optional[str] = None) -> List[Item]:
        return [i for i in self.items if i.status == "warn" and (level is None or i.level == level)]

    def evaluated(self, level: str) -> bool:
        """True when the level produced at least one non-skip item."""
        return any(i.status != "skip" for i in self.by_level(level))

    def passed(self, level: str) -> bool:
        """No `fail` at this level. A level that was not evaluated (only skips) is not passed."""
        return self.evaluated(level) and not self.failures(level)

    def spr(self) -> bool:
        """Sewability pass (CONVENTIONS §5/§8.4): T1 and T2 were evaluated and have no `fail`."""
        return self.passed("T1") and self.passed("T2")

    def status(self, level: str) -> str:
        if not self.evaluated(level):
            return "skip"
        if self.failures(level):
            return "fail"
        if self.warnings(level):
            return "warn"
        return "pass"

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"pattern": self.pattern, "spr": self.spr()}
        for lv in LEVELS:
            out[lv] = {"status": self.status(lv), "n_fail": len(self.failures(lv)), "n_warn": len(self.warnings(lv)),
                       "fail_checks": sorted({i.check for i in self.failures(lv)}),
                       "warn_checks": sorted({i.check for i in self.warnings(lv)})}
        return out

    def to_json(self) -> Dict[str, Any]:
        return {"format": "sewcheck-report", "pattern": self.pattern, "summary": self.summary(),
                "items": [i.to_dict() for i in self.items], "meta": _clean(self.meta)}

    def save(self, path) -> None:
        from pathlib import Path
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Report":
        return Report(d.get("pattern", ""), [Item.from_dict(i) for i in d.get("items", [])], d.get("meta", {}))

    def __str__(self) -> str:
        s = self.summary()
        head = " ".join(f"{lv}={s[lv]['status']}" for lv in LEVELS)
        lines = [f"[{self.pattern}] SPR={'PASS' if s['spr'] else 'FAIL'}  {head}"]
        for it in self.items:
            if it.status in ("fail", "warn"):
                v = f" {it.value:.3g}{it.unit}" if it.value is not None else ""
                lines.append(f"  {it.level:3s} {it.status.upper():4s} {it.check:28s}{v}  {it.message}  {it.ids}")
        return "\n".join(lines)
