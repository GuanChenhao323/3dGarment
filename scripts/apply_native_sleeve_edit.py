"""Apply a donor's sleeve edit to a restored native source cut, preserving unselected panels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from test_subdivision_sleeve_edits import morph
from transfer_sleeve_mounts import move_mounts


def apply_edit(source, before, after, side, *, transfer_placement=False):
    sides = ("left", "right") if side == "both" else (side,)
    if any(s not in ("left", "right") for s in sides):
        raise ValueError("Expected left, right, or both")
    active = []
    for s in sides:
        changed = False
        for half in ("f", "b"):
            name = f"{s}_sleeve_{half}"
            panels = [v["pattern"]["panels"][name] for v in (source, before, after)]
            changed |= any(
                panels[1][key] != panels[2][key] for key in ("vertices", "edges")
            )
        if changed:
            active.append(s)
    result = source
    if active:
        result, reason, _ = morph(
            source, before, after, "arc", side=active[0] if len(active) == 1 else None
        )
        if result is None:
            raise ValueError(f"Cannot transfer these sleeve boundaries: {reason}")
    if transfer_placement:
        result = move_mounts(result, before, after, sides)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Restored source pattern")
    p.add_argument("before", type=Path, help="Donor before the requested edit")
    p.add_argument("after", type=Path, help="Same donor after the edit")
    p.add_argument("output", type=Path)
    p.add_argument("--side", required=True, choices=("left", "right", "both"))
    p.add_argument(
        "--transfer-placement",
        action="store_true",
        help="Also move the sleeve and its sewn attachments by the donor translation in the avatar frame",
    )
    a = p.parse_args()
    result = apply_edit(
        read(a.source),
        read(a.before),
        read(a.after),
        a.side,
        transfer_placement=a.transfer_placement,
    )
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        staged = Path(tmp) / "edited.json"
        staged.write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged.replace(a.output)


if __name__ == "__main__":
    main()
