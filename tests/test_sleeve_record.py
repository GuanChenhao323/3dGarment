"""Lock the on-disk sleeve record so sender and receiver can be upgraded separately."""

import unittest
from itertools import product

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves, update_origins


class SleeveRecordTests(unittest.TestCase):
    bounds = ((1, 64), (1, 127))

    def test_placement_preserves_existing_offset_and_orientation(self):
        def cut(x, angle):
            return {
                "properties": {"units_in_meter": 100},
                "pattern": {
                    "panels": {
                        "sleeve": {"translation": [x, 5, 2], "rotation": [angle, 0, 0]}
                    }
                },
            }

        receipt = cut(7, 45)
        self.assertEqual(update_origins(receipt, cut(2, 0), cut(5, 0)), cut(10, 45))
        self.assertEqual(receipt, cut(7, 45))
        wrong_units = cut(2, 0)
        wrong_units["properties"]["units_in_meter"] = 1000
        with self.assertRaises(ValueError):
            update_origins(receipt, wrong_units, cut(5, 0))

    def test_wire_examples_and_clipping(self):
        for mask, values, wire, expected in (
            ("00", (1, 1), b"\x00", (1, 1)),
            ("01", (1, 1), b"\x41", (1, 3)),
            ("10", (90, 1), b"\xbf", (64, 1)),
            ("11", (2, 127), b"\xc1\xfc", (2, 127)),
        ):
            self.assertEqual(pack_sleeves(mask, values, self.bounds), wire)
            self.assertEqual(unpack_sleeves(wire, self.bounds), expected)

    def test_all_settings_have_distinct_frames(self):
        codes = set()
        for left, right in product(range(64), repeat=2):
            mask = f"{int(left > 0)}{int(right > 0)}"
            values = (1 + left, 1 + 2 * right)
            packet = pack_sleeves(mask, values, self.bounds)
            self.assertEqual(unpack_sleeves(packet, self.bounds), values)
            codes.add(packet)
        self.assertEqual(len(codes), 4096)

    def test_noncanonical_frames_are_rejected(self):
        for packet in (b"", b"\x01", b"\x80", b"\xc0\x00", b"\x00\x00", b"\xff\xff"):
            with self.assertRaises(ValueError):
                unpack_sleeves(packet, self.bounds)
