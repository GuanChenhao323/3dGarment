import unittest
from math import inf, nextafter

from sewable.core.sleeve_menu import (
    menu_edges,
    pack_menu_unilateral,
    unpack_menu_unilateral,
)
from sewable.core.sleeve_prefix import (
    pack_center_unilateral,
    pack_prefix,
    reduce_center_unilateral,
    unpack_prefix,
)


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

    def test_reduction_queries_only_when_the_record_straddles_the_request(self):
        bounds = ((1, 2), (1, 3))
        for side, (_, upper) in enumerate(bounds):
            mask = ("10", "01")[side]
            for decrement in (0.025, 0.05, 0.1, (upper - 1) / 95):
                cutoff = 1 + decrement

                def word(q):
                    return pack_center_unilateral(
                        mask, (q, 1) if side == 0 else (1, q), bounds
                    )

                crossing = (
                    word(cutoff)
                    if word(cutoff) == word(nextafter(cutoff, inf))
                    else None
                )
                sources = [cutoff, nextafter(cutoff, inf), nextafter(cutoff, 1.0)]
                sources.extend(1 + (k + 0.5) * (upper - 1) / 95 for k in range(95))
                for source in sources:
                    packet = word(source)
                    reduced = reduce_center_unilateral(packet, bounds, decrement)
                    self.assertEqual(reduced is None, packet == crossing)
                    if reduced is None:
                        reduced = reduce_center_unilateral(
                            packet, bounds, decrement, survives=source > cutoff
                        )
                    self.assertEqual(reduced[side] > 1, source > cutoff)
                    self.assertEqual(reduced[1 - side], 1.0)

    def test_shared_menu_preserves_decisions_at_and_across_each_threshold(self):
        bounds = ((1, 2), (1, 3))
        menu = (0.10, 0.025, 0.05, 0.05)
        for side, (_, upper) in enumerate(bounds):
            edges = menu_edges(upper, menu)
            self.assertEqual(len(edges), 96)
            for d in menu:
                cut = 1.0 + d
                self.assertIn(cut, edges)
                for q in (nextafter(cut, 1.0), cut, nextafter(cut, inf)):
                    amounts = (q, 1.0) if side == 0 else (1.0, q)
                    wire = pack_menu_unilateral(
                        ("10", "01")[side], amounts, bounds, menu
                    )
                    decoded = unpack_menu_unilateral(wire, bounds, menu)
                    self.assertEqual(decoded[side] > cut, q > cut)
            for k in range(95):
                wire = bytes([1 + 95 * side + k])
                decoded = unpack_menu_unilateral(wire, bounds, menu)
                self.assertEqual(
                    pack_menu_unilateral(("10", "01")[side], decoded, bounds, menu),
                    wire,
                )
        with self.assertRaises(ValueError):
            menu_edges(2.0, [i / 100 for i in range(1, 96)])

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
