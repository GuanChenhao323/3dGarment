import unittest

from sewable.core.sleeve_prefix import pack_prefix, unpack_prefix


class SleevePrefixTest(unittest.TestCase):
    def test_every_record_and_its_stream_boundary(self):
        bounds = ((1, 2), (1, 3))
        words = {pack_prefix("00", (1, 1), bounds)}
        for side in range(2):
            for tick in range(1, 96):
                q = [1.0, 1.0]
                q[side] += tick * (side + 1) / 95
                word = pack_prefix(("10", "01")[side], q, bounds)
                self.assertEqual(tuple(q), unpack_prefix(word, bounds))
                self.assertLess(word[0], 192)
                words.add(word)
        for left in range(1, 128):
            for right in range(1, 128):
                q = (1 + left / 127, 1 + 2 * right / 127)
                word = pack_prefix("11", q, bounds)
                self.assertGreaterEqual(word[0], 192)
                self.assertEqual(q, unpack_prefix(word, bounds))
                words.add(word)
        self.assertEqual(len(words), 191 + 127**2)

    def test_reject_noncanonical_records(self):
        for word in (
            b"",
            bytes([191]),
            bytes([192]),
            bytes([192, 0]),
            bytes([200, 0]),
            bytes([0, 1]),
        ):
            with self.assertRaises(ValueError):
                unpack_prefix(word, ((1, 2), (1, 2)))
