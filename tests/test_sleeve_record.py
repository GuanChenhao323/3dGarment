"""Lock the on-disk sleeve record so sender and receiver can be upgraded separately."""

import unittest
from itertools import product

from sewable.core.sleeve_record import (
    pack_length_update,
    pack_sleeves,
    pack_unilateral_edit,
    unpack_length_update,
    unpack_sleeves,
    unpack_unilateral_edit,
    update_origins,
)


class SleeveRecordTests(unittest.TestCase):
    bounds = ((1, 64), (1, 127))

    def test_joint_byte_preserves_the_tick_and_distinguishes_all_histories(self):
        for tick, edition, side in product(range(64), (0, 1), ("left", "right")):
            wire = pack_unilateral_edit(side, edition, tick, (0, 63))
            self.assertEqual(
                wire, bytes([tick * 4 + edition * 2 + int(side == "right")])
            )
            self.assertEqual(
                unpack_unilateral_edit(wire, (0, 63)), (side, edition, tick)
            )
        for wire in (b"", b"ab"):
            with self.assertRaises(ValueError):
                unpack_unilateral_edit(wire, (0, 63))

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

    def test_later_length_record(self):
        bounds = (0.15, 1.35)
        for tick in range(64):
            wire = bytes([tick << 2])
            value = unpack_length_update(wire, bounds)
            self.assertAlmostEqual(
                value, bounds[0] + tick * (bounds[1] - bounds[0]) / 63
            )
            self.assertEqual(pack_length_update(value, bounds), wire)
        for b in range(256):
            if b & 3:
                with self.assertRaises(ValueError):
                    unpack_length_update(bytes([b]), bounds)
        with self.assertRaises(ValueError):
            pack_length_update(2.0, bounds)
        with self.assertRaises(ValueError):
            unpack_length_update(b"", bounds)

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

    def test_bilateral_extension_round_trip_and_legacy_prefix(self):
        bounds = ((1, 128), (1, 255))
        for left, right in product(range(1, 128), repeat=2):
            values = (1 + left, 1 + 2 * right)
            packet = pack_sleeves("11", values, bounds, bilateral_bits=7)
            self.assertEqual(packet, ((left << 7) | right).to_bytes(2, "big"))
            self.assertEqual(unpack_sleeves(packet, bounds), values)
        for mask in ("00", "01", "10"):
            self.assertEqual(
                pack_sleeves(mask, (2, 3), bounds, bilateral_bits=7),
                pack_sleeves(mask, (2, 3), bounds),
            )
        for packet in (bytes.fromhex("0080"), bytes.fromhex("0001")):
            with self.assertRaises(ValueError):
                unpack_sleeves(packet, bounds)

    def test_noncanonical_frames_are_rejected(self):
        for packet in (b"", b"\x01", b"\x80", b"\xc0\x00", b"\x00\x00", b"\xff\xff"):
            with self.assertRaises(ValueError):
                unpack_sleeves(packet, self.bounds)
