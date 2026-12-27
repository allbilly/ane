"""Offline structural checks; H12_REFERENCE_ROOT enables compiler comparisons."""
import os
from pathlib import Path
from struct import unpack_from
import unittest

import h12
from h12_dynamic import SHAPES, dynamic
from h12_image import image, ident


class Image(unittest.TestCase):
    def test_layout(self):
        for m in (32, 128):
            for n, k in SHAPES:
                with self.subTest(m=m, n=n, k=k):
                    blob = image(m, n, k)
                    self.assertEqual(len(blob), 65536)
                    self.assertEqual(h12.text(blob), dynamic(m, n, k))
                    names = h12.mappings(blob)
                    self.assertEqual(names, {4: "lhs", 5: "product", 6: "rhs"})
                    flow = [h12.memory_info(task, names) for task in h12.decode(h12.text(blob))]
                    self.assertEqual(flow[0]["read"]["region"], "rhs")
                    self.assertEqual(flow[-1]["write"]["region"], "product")
                    self.assertEqual({item["read"]["region"] for item in flow},
                                     {"rhs", "lhs", "scratch"})
                    self.assertTrue(ident(blob).startswith(b"FreeANE"))
                    count, length = unpack_from("<II", blob, 16)
                    pos, regions, ports = 32, [], {}
                    for _ in range(count):
                        cmd, size = unpack_from("<II", blob, pos)
                        self.assertEqual(size % 8, 0)
                        if cmd == 25:
                            address, length_vm = unpack_from("<QQ", blob, pos+24)
                            self.assertEqual(address % 16384, 0)
                            if regions:
                                self.assertGreaterEqual(address, regions[-1][1])
                            regions.append((address, address+length_vm))
                        if cmd == 64:
                            name = blob[pos+24:pos+size].rstrip(b"\0")
                            ports[name] = unpack_from("<Q", blob, pos+16)[0]
                        if cmd == 2:
                            start, num, strings, total = unpack_from("<4I", blob, pos+8)
                            self.assertEqual(start, 32+length)
                            self.assertEqual(strings, start+16*num)
                            self.assertLessEqual(strings+total, 32768)
                            for j in range(num):
                                label, kind, section, _, value = unpack_from("<IBBHQ", blob, start+16*j)
                                self.assertLess(label, total)
                                if kind == 15:
                                    name = blob[strings+label:strings+total].split(b"\0")[0]
                                    self.assertEqual(ports[name], value)
                                    self.assertEqual(regions[section][0], value)
                        pos += size
                    self.assertEqual(pos, 32+length)
                    self.assertEqual(set(ports), {b"lhs", b"product", b"rhs"})

    def test_reject(self):
        with self.assertRaises(ValueError):
            image(32, 576, 576, bytes(32768))
        with self.assertRaises(ValueError):
            image(64, 576, 576)

    @unittest.skipUnless(os.getenv("H12_REFERENCE_ROOT"), "set H12_REFERENCE_ROOT for offline fixtures")
    def test_compiler(self):
        seen, count = set(), 0
        for path in Path(os.environ["H12_REFERENCE_ROOT"]).rglob("dynamic-*-h12/model.hwx"):
            dims = tuple(map(int, path.parent.name.split("-")[1:4]))
            expected = path.read_bytes()
            label = ident(expected)
            # No compiler byte content supplied to the writer for this check.
            # Preserve only record length so downstream table offsets agree.
            blank = image(*dims, bytes(len(label)))
            start = expected.index(b"ANEC v1\n")
            self.assertTrue(blank == expected[:start]+bytes(len(label))+expected[start+len(label):], path)
            self.assertTrue(image(*dims, label) == expected, path)
            seen.add(dims)
            count += 1
        self.assertEqual(seen, {(m,n,k) for m in (32,128) for n,k in SHAPES})
        print(f"{count} images: independent non-diagnostic bytes and complete metadata replay matched")
