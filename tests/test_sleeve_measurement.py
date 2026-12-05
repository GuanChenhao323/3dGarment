import unittest

from sewable.core.sleeve_measurement import (
    pack_measured_pair,
    pack_precise_pair,
    read_measured_pair,
    read_precise_pair,
)


class MeasurementRecordTests(unittest.TestCase):
    def test_center_and_overflow(self):
        b = ((1, 2), (1, 3))
        q = (1 + 32 / 127, 1 + 80 * 2 / 127)
        step = 1 / (127 * 8)
        wire = pack_measured_pair(q, (q[0] - 3 * step, q[1] + 0.2), b)
        self.assertEqual(wire[-1], 0x4F)
        self.assertEqual(
            read_measured_pair(wire, (q[0] - 3.3 * step, q[1] + 0.2), b),
            (q, (True, False)),
        )
        self.assertEqual(
            read_measured_pair(wire, (q[0] - 4 * step, q[1] + 0.2), b)[1],
            (False, False),
        )

    def test_high_precision_requires_measured_active_state(self):
        b = ((1, 2), (1, 2))
        w = pack_precise_pair((2, 2), b)
        self.assertEqual(w, b"\xff\xff\xff")
        self.assertEqual(
            read_precise_pair(w, (2, 2), (False, True), b), ((2, 2), (False, True))
        )
        with self.assertRaises(ValueError):
            read_measured_pair(w, (2, 2), b)
        with self.assertRaises(ValueError):
            read_precise_pair(b"\xc0\x00\x00", (2, 2), (True, True), b)
