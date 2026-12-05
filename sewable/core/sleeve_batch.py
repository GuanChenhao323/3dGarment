"""Bit-packed batch framing for full sleeve records or the shared residue codec."""


def pack_batch(records, *, residues):
    """Input is the canonical full packet for each garment, with optional ten-bit unilateral escapes."""
    data = bytearray()
    word = bits = 0

    def put(value, width):
        nonlocal word, bits
        word = (word << width) | value
        bits += width
        while bits >= 8:
            bits -= 8
            data.append(word >> bits)
            word &= (1 << bits) - 1

    for packet in records:
        if packet == b"\0":
            put(0, 2)
        elif len(packet) == 1 and packet[0] >> 6 in (1, 2) and packet[0] & 63:
            put(packet[0], 8)
        elif len(packet) == 2 and packet[0] >= 248:
            side, high = divmod(packet[0] - 248, 4)
            tick = (high << 8) | packet[1]
            if not tick:
                raise ValueError("Empty extended unilateral amount")
            put(2 - side, 2)
            put(0, 6)
            put(tick, 10)
        elif len(packet) == 2 and packet[0] < 64:
            value = int.from_bytes(packet, "big")
            left, right = divmod(value, 128)
            if not left or not right:
                raise ValueError("Empty bilateral amount")
            put(3, 2)
            if residues:
                put(11 * ((left - 1) % 11) + (right - 1) % 11, 7)
            else:
                put(value, 14)
        else:
            raise ValueError(
                "Expected a complete seven-bit bilateral or unilateral source record"
            )
    if bits:
        data.append(word << (8 - bits))
    return bytes(data)


def unpack_batch(data, count, *, residues):
    """Return full source packets, or first-round packets ready for residue decoding."""
    packets, used = unpack_batch_prefix(data, count, residues=residues)
    if used != len(data):
        raise ValueError("Unexpected trailing bytes")
    return packets


def unpack_batch_prefix(data, count, *, residues):
    """Read a byte-padded record stream from the front of a larger message."""
    if count < 0:
        raise ValueError("Negative garment count")
    pos = 0

    def take(width):
        nonlocal pos
        end = pos + width
        if end > 8 * len(data):
            raise ValueError("Truncated batch")
        word = int.from_bytes(data[pos // 8 : (end + 7) // 8], "big")
        pos = end
        return (word >> ((-end) % 8)) & ((1 << width) - 1)

    packets = []
    for _ in range(count):
        state = take(2)
        if state == 0:
            p = b"\0"
        elif state == 3:
            if residues:
                value = take(7)
                if value >= 121:
                    raise ValueError("Undefined residue pair")
                p = bytes([127 + value])
            else:
                value = take(14)
                if not value >> 7 or not value & 127:
                    raise ValueError("Empty bilateral amount")
                p = value.to_bytes(2, "big")
        else:
            tick = take(6)
            if tick:
                p = bytes(
                    [
                        tick + (63 if state == 1 else 0)
                        if residues
                        else (state << 6) | tick
                    ]
                )
            else:
                extended = take(10)
                if not extended:
                    raise ValueError("Empty extended unilateral amount")
                p = bytes([248 + 4 * (2 - state) + (extended >> 8), extended & 255])
        packets.append(p)
    used = (pos + 7) // 8
    if pos % 8 and data[used - 1] & ((1 << (-pos % 8)) - 1):
        raise ValueError("Unexpected nonzero padding")
    return packets, used
