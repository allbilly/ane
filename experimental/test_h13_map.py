"""Run from the root: python3 -m unittest experimental.test_h13_map"""
import contextlib
import io
import json
from pathlib import Path
import struct
import unittest

import hwx_parsing as hwx


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


class H13Map(unittest.TestCase):
    def test_blocks(self):
        for start, count in ((0, 16), (0x4800, 18), (0x8800, 4), (0xc800, 5),
                             (0x13800, 28), (0x17800, 7), (0x1f800, 62)):
            for i in range(count):
                self.assertTrue(hwx.get_m1_reg_name(start + i*4))
        self.assertEqual(hwx.get_m1_reg_name(0x13838), "Fmt")
        self.assertEqual(hwx.get_m1_reg_name(0x1f8c4), "CoeffBfrSize[15]")
        self.assertEqual(len(hwx.H13_AUDITED_MASKS), 21)

    def test_state(self):
        # 44-byte extended header, two writes, alignment then 48-byte task.
        first = words(0, 11 << 16, 0, 0, 0, 0, 1 << 24, 64, 0, 0, 7,
                      0xc804, 0x121c10, 0x4820, 144, 0)
        second = words(1 | (1 << 25), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x4820, 0)
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            hwx.parse_hwx(first + second, 4, True)
        a, b = json.loads(stream.getvalue())["tasks"]
        self.assertEqual(len(a["registers"]), 2)
        regs = {x["name"]: x for x in b["registers"]}
        self.assertTrue(regs["MACCfg"]["inherited"])
        self.assertEqual(regs["MACCfg"]["unknown_bits"], "0x00100000")
        self.assertEqual(regs["SecondChannelStride"]["confidence"], "inferred")
        self.assertFalse(regs["SecondChannelStride"]["inherited"])
        self.assertEqual(regs["SecondChannelStride"]["val"], "0x00000000")
        for bad in (first[:40], first + second[:-4], first[:28]+words(4)+first[32:],
                    second[:-8]+words(0x1fffc | 1 << 26, 1, 2)):
            with self.assertRaises(ValueError):
                list(hwx.h13_tasks(bad))

    def test_legacy_export(self):
        path = Path(__file__).resolve().parents[1] / "hwx/mul.hwx"
        task, = hwx.h13_tasks(hwx.parse_macho(path.read_bytes()))
        self.assertEqual(task[2][0x8800//4], 0x80004)
