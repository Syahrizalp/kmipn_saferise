import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "app"))
try:
    import serial  # noqa: F401
except ImportError:
    fake = types.ModuleType("serial")
    fake.Serial, fake.SerialException = object, Exception
    sys.modules["serial"] = fake

from dfplayer import CMD_PLAY_TRACK, CMD_SET_VOLUME, build_packet, parse_frames  # noqa: E402


def legacy(command, p1, p2):
    """Rumus paket versi lama (sebelum refactor) sebagai pembanding."""
    packet = bytearray([0x7E, 0xFF, 0x06, command, 0x00, p1, p2])
    checksum = 0xFFFF - sum(packet[1:7]) + 1
    packet.append((checksum >> 8) & 0xFF)
    packet.append(checksum & 0xFF)
    packet.append(0xEF)
    return bytes(packet)


class DFPlayerProtocolTests(unittest.TestCase):
    def test_packet_identical_to_legacy_and_known_vector(self):
        for cmd, p1, p2 in ((CMD_PLAY_TRACK, 0, 1), (CMD_SET_VOLUME, 0, 20), (0x16, 0, 0), (0x0C, 0, 0)):
            self.assertEqual(build_packet(cmd, p1, p2), legacy(cmd, p1, p2))
        # vektor dari datasheet: putar track 1 = 7E FF 06 03 00 00 01 FE F7 EF
        self.assertEqual(build_packet(0x03, 0, 1).hex(), "7eff06030000" "01fef7ef")

    def test_feedback_flag(self):
        self.assertEqual(build_packet(0x03, 0, 1, feedback=1)[4], 1)

    def test_parse_frames_with_garbage_and_checksum(self):
        init = build_packet(0x3F, 0, 0x02)           # laporan init: kartu SD online
        err = build_packet(0x40, 0, 0x06)            # error: file tidak ditemukan
        data = b"\x00\x13" + init + b"\xaa" + err + b"\x7e\xff\x06"  # sampah + frame terpotong
        frames = parse_frames(data)
        self.assertEqual([(f["cmd"], f["param2"]) for f in frames], [(0x3F, 0x02), (0x40, 0x06)])
        self.assertTrue(all(f["checksum_ok"] for f in frames))
        bad = bytearray(init)
        bad[8] ^= 0xFF
        self.assertFalse(parse_frames(bytes(bad))[0]["checksum_ok"])
        self.assertEqual(parse_frames(b""), [])


if __name__ == "__main__":
    unittest.main()
