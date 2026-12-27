import hashlib
import struct
import unittest

import h12
from h12_dynamic import dynamic


class H12(unittest.TestCase):
    def test_grouped_mappings(self):
        from h12_image import command, segment, state
        base = 0x30000000
        commands = [segment(b"__FVMLIB", base, 0x24000, 1)]
        for j in range(3):
            commands.append(command(64, struct.pack("<QQ", 24, base+j*0xc000)
                                    + f"x{j}".encode()+b"\0"))
        commands.append(state({2: 1, 3: 20, 12: base}, b""))
        header = struct.pack("<8I", 0xbeefface, 128, 3, 2, len(commands),
                             sum(map(len, commands)), 0, 0)
        names = h12.mappings(header+b"".join(commands))
        self.assertEqual(names.resolve(4, 0xbfff), "x0")
        self.assertEqual(names.resolve(4, 0xc000), "x1")
        self.assertEqual(names.resolve(4, 0x18000), "x2")
        self.assertEqual(names.resolve(4, 0x24000), "region4")

    def test_dynamic(self):
        # SHA-256 of compiler __text only, independent of container metadata.
        expected = {
            (32, 576, 576): "d63464031dcd08701572f0a5cbed76dbc5d37dc3f63a0d05c861a4cdffb6ca5a",
            (32, 192, 576): "c2c40f6c40318f6805a97bf6efad82f67882e0a6cd354d0ce81f2c741a25a4e7",
            (32, 1536, 576): "4acb09244f40acb740232a7461e96a7d91917ebbcf84ceff61904cc0c76ef3ff",
            (32, 576, 1536): "dd5b2329b97e580c6189c20d2b3916f2106080169cdc6d545b6a06a0c1b6eba7",
            (128, 576, 576): "e2b4d553a3e10260dfc9bb4177fbf3d2d6c20b16076c1e7793ae5745641f5b5e",
            (128, 192, 576): "d460fb2426d2a2a1a054b9df1bd1e1a636e21a6217e99a4ddf23731806925a63",
            (128, 1536, 576): "8b55c912ddb399e428390ff5e6d2b0f5432aab36001a528533dc63f4983132f5",
            (128, 576, 1536): "9dcd1e5b83b2cb9c1c6c3109df18d4ebc57a514c4bb4fe06a979a396381cf8af",
        }
        for shape, digest in expected.items():
            with self.subTest(shape=shape):
                m, n, k = shape
                data = dynamic(*shape)
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
                tasks = h12.decode(data)
                info = h12.projection_info(tasks)
                self.assertEqual(tuple(info[d] for d in "mnk"), shape)
                ranges = []
                for tile in info["tiles"]:
                    self.assertEqual(tile["kind"], "dynamic")
                    self.assertEqual(tile["active_lanes"]*8, tile["outputs"])
                    src = dict(tasks[tile["activation_task"]]["writes"])
                    self.assertEqual(src[0][:4], (65536+k, 0x22, m, m))
                    ranges.extend(tile["kernel_ranges"])
                base = src[0x10800][1]
                self.assertEqual(sorted(ranges), [(base+16*k*j, 16*k) for j in range(m//8)])
        for shape in ((64, 576, 576), (32, 192, 1536)):
            with self.assertRaises(ValueError):
                dynamic(*shape)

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
