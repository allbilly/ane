import struct
import unittest

import h12


class H12(unittest.TestCase):
    def test_projection(self):
        for rows in (64, 96, 128, 160, 256):
            tasks = h12.decode(h12.projection576(rows))
            info = h12.projection_info(tasks)
            self.assertEqual((info["m"], info["n"], info["k"]), (rows, 576, 576))
            self.assertEqual(len(tasks), 3)
            self.assertEqual(dict(tasks[0]["writes"])[0x4800][3], min(rows*2, 256))
            end = 0
            for task in tasks[1:]:
                for _, (_, offset, size) in task["writes"][:8]:
                    self.assertEqual(offset, end)
                    end += size
            self.assertEqual(end, 576*576*2)
        with self.assertRaises(ValueError):
            h12.projection576(32)

    def test_chain(self):
        first = struct.pack("<10I", 0, 0, 0, 0, 0, 40, 0, 0x4800, 9, 0)
        last = struct.pack("<11I", 1, 0, 0, 0, 1 << 24, 0, 0, 3, 0x4000000, 2, 4)
        tasks = h12.decode(first+last)
        self.assertEqual(tasks[1]["writes"], [(0, (2, 4))])
        self.assertEqual(h12.encode(tasks), first+last)
        with self.assertRaises(ValueError):
            h12.decode(first+last[:-4])
        with self.assertRaises(ValueError):
            h12.decode(first+first)
