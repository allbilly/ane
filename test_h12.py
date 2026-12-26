import struct
import unittest

import h12


class H12(unittest.TestCase):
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
