import unittest

import numpy as np

from sewable.core.cap_handoff import (
    control_upper_mm,
    decode_cap_controls,
    pack_cap_controls,
    restore_cap_controls,
)


class CubicHandoffTests(unittest.TestCase):
    def test_arbitrary_controls_share_a_repair_bound(self):
        rng = np.random.default_rng(938)
        for _ in range(30):
            template = rng.uniform(-0.3, 1, (2, 2, 2))
            source = template + rng.normal(0, 0.12, (2, 2, 2))
            chords = (95.0, 225.0)
            packet = pack_cap_controls(source, template, chords)
            direct = pack_cap_controls(source, template, chords, subset=False)
            self.assertLessEqual(len(packet), len(direct))
            intact, kept = restore_cap_controls(packet, source, template, chords)
            self.assertEqual(kept, (True, True))
            np.testing.assert_array_equal(intact, source)
            fixed, _ = restore_cap_controls(
                packet, source + rng.normal(0, 0.05, (2, 2, 2)), template, chords
            )
            for s, f, c in zip(source, fixed, chords, strict=True):
                self.assertLessEqual(control_upper_mm(s, f, c), 2.98 + 1e-10)

    def test_signed_multibyte_and_invalid_encodings(self):
        template = np.zeros((2, 2, 2))
        source = template.copy()
        source[0, 0] = [-2.0, 1.1]
        wire = pack_cap_controls(source, template, (160, 80))
        self.assertGreater(len(wire), 3)
        decoded = decode_cap_controls(wire, template, (160, 80))
        np.testing.assert_allclose(decoded, source, atol=0.01)
        for bad in (b"", b"\x01", b"\x01\x80\x00", b"\x00\x01", b"\x08\x00"):
            with self.assertRaises(ValueError):
                decode_cap_controls(bad, template, (160, 80))
