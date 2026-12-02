
"""End-to-end protection helpers for AEB CAN messages."""


def crc8(data: bytes) -> int:
    """Calculate CRC-8/SAE-J1850."""
    crc = 0xFF

    for byte in data:
        crc ^= byte

        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x1D) & 0xFF
            else:
                crc = (crc << 1) & 0xFF

    return crc ^ 0xFF


def protect_payload(payload: bytes) -> bytes:
    """Insert CRC into the last byte."""
    if len(payload) != 8:
        raise ValueError("CAN payload must contain 8 bytes")

    protected = bytearray(payload)
    protected[7] = crc8(protected[:7])

    return bytes(protected)


def verify_payload(payload: bytes) -> bool:
    """Check whether the received CRC is correct."""
    if len(payload) != 8:
        return False

    calculated_crc = crc8(payload[:7])
    received_crc = payload[7]

    return calculated_crc == received_crc


class AliveCounter:
    """Generate a rolling 4-bit alive counter."""

    def __init__(self):
        self.counter = 0

    def next(self) -> int:
        value = self.counter
        self.counter = (self.counter + 1) % 16
        return value


def counter_is_valid(previous: int | None, current: int) -> bool:
    """Validate a received alive counter."""

    if not 0 <= current <= 15:
        return False

    if previous is None:
        return True

    if not 0 <= previous <= 15:
        return False

    difference = (current - previous) % 16

    return difference in (1, 2)
