"""Check offset, escape and batch-end boundaries independently of the paired CAD replay."""

import unittest

from sewable.core.sleeve_batch import pack_batch, unpack_batch, unpack_batch_prefix


class SleeveBatchTests(unittest.TestCase):
    def test_known_mixed_stream(self):
        records = [b"\0", bytes([129]), bytes([0, 255]), bytes([255, 255]), b"\0"]
        for residues, bilateral, second in (
            (False, "00000011111111", records),
            (
                True,
                "0000101",
                [b"\0", bytes([1]), bytes([132]), bytes([255, 255]), b"\0"],
            ),
        ):
            bits = (
                "00" + "10000001" + "11" + bilateral + "01000000" + "1111111111" + "00"
            )
            bits += "0" * ((-len(bits)) % 8)
            wire = int(bits, 2).to_bytes(len(bits) // 8, "big")
            self.assertEqual(pack_batch(records, residues=residues), wire)
            self.assertEqual(unpack_batch(wire, 5, residues=residues), second)
            self.assertEqual(
                unpack_batch_prefix(wire + b"tail", 5, residues=residues),
                (second, len(wire)),
            )
            for malformed in (
                wire[:-1],
                wire + b"\0",
                wire[:-1] + bytes([wire[-1] | 1]),
            ):
                with self.assertRaises(ValueError):
                    unpack_batch(malformed, 5, residues=residues)

    def test_reject_unused_symbols(self):
        for packet in (b"", b"\x40", b"\xff", b"\x00\x7f", b"\xf8\x00"):
            with self.assertRaises(ValueError):
                pack_batch([packet], residues=True)
        with self.assertRaises(ValueError):
            unpack_batch(bytes([255, 128]), 1, residues=True)
        for mode in (True, False):
            self.assertEqual(unpack_batch(b"", 0, residues=mode), [])
