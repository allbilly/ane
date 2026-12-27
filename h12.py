"""Offline H12 Espresso projection task decoder. Unknown fields stay raw."""
import struct


class Regions(dict):
    def __init__(self):
        super().__init__()
        self.bases = {}
        self.ranges = []

    def resolve(self, selector, offset):
        if selector not in self.bases:
            return self.get(selector, f"region{selector}")
        address = self.bases[selector] + offset
        for start, end, name in self.ranges:
            if start <= address < end:
                return name
        return f"region{selector}"


def mappings(blob):
    """Resolve selector bases and mapped-region ranges for a single procedure."""
    pos = 32
    names = Regions()
    sizes = {}
    for _ in range(struct.unpack_from("<I", blob, 16)[0]):
        cmd, size = struct.unpack_from("<II", blob, pos)
        if size < 8 or pos+size > len(blob):
            raise ValueError("invalid load command")
        if cmd == 25 and size >= 72 and blob[pos+8:pos+24].rstrip(b"\0") == b"__FVMLIB":
            start, length = struct.unpack_from("<QQ", blob, pos+24)
            sizes[start] = length
        if cmd == 4 and size >= 80 and struct.unpack_from("<I", blob, pos+8)[0] == 1:
            for index, addr in enumerate(struct.unpack_from("<4Q", blob, pos+48), 4):
                if addr:
                    names.bases[index] = addr
        if cmd == 0x40:
            offset, = struct.unpack_from("<I", blob, pos+8)
            if not 24 <= offset < size:
                raise ValueError("invalid mapping name")
            addr, = struct.unpack_from("<Q", blob, pos+16)
            label = blob[pos+offset:pos+size].split(b"\0")[0].decode()
            names.ranges.append((addr, addr+sizes.get(addr, 0), label))
        pos += size
    # A single FVMLIB segment can contain several adjacent named ports.
    starts = sorted((start, name) for start, _, name in names.ranges)
    names.ranges.clear()
    for i, (start, name) in enumerate(starts):
        end = next((base+size for base, size in sizes.items()
                    if base <= start < base+size), start)
        if i+1 < len(starts):
            end = min(end, starts[i+1][0])
        names.ranges.append((start, end, name))
    for index in names.bases:
        names[index] = names.resolve(index, 0)
    return names


def memory_info(task, names=None):
    """Observed H12 graph dataflow. Retain selectors even for local accesses."""
    h = task["header"]
    local = dict(task["writes"])[0x4800]
    # Direction inferred from adjacent local producers/consumers. These
    # fields do not describe every edge, nor prove barrier timing.
    result = {"next": h[5], "lane_mask": h[6] >> 16 & 255,
              "phase_bits": h[4] & 0x9800,
              "pair_producer": bool(h[4] & 0x4000),
              "pair_consumer": bool(h[4] & 0x2000)}
    for index, role in enumerate(("read", "write")):
        control, base, stride, span = local[1+index*4:5+index*4]
        external = bool(h[4] & (1 << (28+index)))
        field = (h[6] >> (4+4*index)) & 15
        selector = field & 7
        region = "local"
        offset = dict(task["writes"])[0x10800 if index else 0xc800][1]
        if external:
            if selector == 3:
                region = "scratch"
            elif isinstance(names, Regions):
                region = names.resolve(selector, offset)
            else:
                region = (names or {}).get(selector, f"region{selector}")
        result[role] = dict(region=region, external=external, selector=selector,
                            dma_offset=offset,
                            selector_flag=field >> 3, local_base=base,
                            local_stride=stride, local_span=span, control=control)
    return result


def projection_info(tasks):
    """Interpret only empirically identified FP16 projection fields."""
    tiles = []
    for index, task in enumerate(tasks):
        regs = dict(task["writes"])
        common = regs.get(0, ())
        if len(common) != 11 or common[1] != 0x22:
            raise ValueError("unsupported common registers")
        mode = common[5]
        if mode == 0x50050041:
            continue  # layout transfer
        if mode not in (0x50054041, 0x50053041):
            raise ValueError("unknown projection mode")
        source = regs[0x18800][0]
        if source not in (0x2001, 0xc001):
            raise ValueError("unknown kernel source")
        fixed = source == 0x2001
        width, height = common[0] & 65535, common[0] >> 16
        if height != 1 or common[4] != common[0]:
            raise ValueError("unexpected projection geometry")
        ranges = []
        for lane in range(8):
            control, offset, length = regs[0x18800 + lane*128]
            if control & 1:
                ranges.append((offset, length))
        tile = dict(task=index, kind="fixed" if fixed else "dynamic",
                    width=width, inputs=common[2], outputs=common[3],
                    kernel_ranges=ranges)
        if not fixed and len(task["header"]) == 8:
            header = task["header"]
            read = regs[0xc800]
            write = regs[0x10800]
            local = regs[0x4800]
            tile.update(activation_task=task["header"][7],
                        rhs_offset=read[1], output_offset=write[1],
                        active_lanes=len(ranges), lane_mask=(header[6] >> 16) & 255,
                        has_successor=bool(header[6] & 0x8000),
                        read_chain_start=bool(read[0] & 0x1000000),
                        read_chain_continues=bool(read[0] & 0x200000),
                        local_row_bytes=local[3], local_tile_bytes=local[4])
        tiles.append(tile)
    if not tiles:
        raise ValueError("no projection")
    if len([t for t in tiles if t["kind"] == "fixed" and
            dict(tasks[t["task"]]["writes"])[0x18800][1] == 0]) > 1:
        raise ValueError("multiple fixed projections")
    fixed = tiles[0]["kind"] == "fixed"
    width = tiles[0]["width"]
    k = tiles[0]["inputs"]
    if any((t["width"], t["inputs"], t["kind"]) != (width, k, tiles[0]["kind"]) for t in tiles):
        raise ValueError("mixed projections")
    channels = sum(t["outputs"] for t in tiles)
    return dict(m=width if fixed else channels, n=channels if fixed else width, k=k, tiles=tiles)


def projection576(rows):
    """Offline FP16 576x576 fixed projection, task section only.

    Control words are empirical for this schedule. No HWX or weights read.
    """
    if rows not in (64, 96, 128, 160, 256):
        raise ValueError("unsupported row count")
    stride = rows*2
    plane = 576*stride
    tile = min(stride, 256)
    shape = 0x10000 | rows
    tasks = []
    for i, channels in enumerate((576, 192, 384)):
        header = [
            (0, 0x1000001, 0x3000002)[i], 0x520000 if i < 2 else 0,
            (0x2008, 0x2000, 0x2022)[i], (0x68, 0x1c00, 0x1c6a)[i],
            (0x1000d800, 0x20002800, 0x20009000)[i], (512, 1024, 0)[i],
            (0xff8bc0, 0xff8db9, 0xff0d09)[i],
        ]
        # Eight independent weight ranges per output tile.
        length = channels*576*2//8
        base = 192*576*2 if i == 2 else 0
        writes = [(0x18800+128*j, (0x2001, base+j*length, length) if i else
                   (0x2000, 0, 64)) for j in range(8)]
        writes.append((0, (shape, 0x22, 576, channels, shape,
                           0x50054041 if i else 0x50050041,
                           0x10001 if i else 0x14001, 1,
                           0x180000 if i else 0x4180000, 0x100000, 0)))
        read = stride if i < 2 else 0
        writes.append((0xc800, ((0xce2001, 0x1222000, 0x222000)[i], 0,
                                read, read, 0x1002031 if read else 0x1000000, 0, 0, 0, 0)))
        if i:
            local = (0, 0x144 if i == 1 else 0x150, 0, stride, plane,
                     0x15a if i == 1 else 0x16a, plane, 0, 0)
        else:
            local = (0, 0x172, plane, tile, tile*576, 0x170, 0, stride, plane)
        writes.extend([(0x4800, local), (0x8800, (0x82, 0x1c00 if i else 0x1c0c, 0, 0, 0x3c00)),
                       (0x10800, (0x4003001 if i else 0x3000, 384*stride if i == 1 else 0,
                                  stride, stride, 0x1302031))])
        tasks.append(dict(header=header, writes=writes, padding=180 if i < 2 else 0))
    return encode(tasks)


def text(blob):
    magic, cpu, subtype, _, commands, size = struct.unpack_from("<6I", blob)
    if (magic, cpu, subtype) != (0xbeefface, 128, 3) or size > len(blob)-32:
        raise ValueError("expected H12 HWX")
    pos = 32
    for _ in range(commands):
        cmd, length = struct.unpack_from("<II", blob, pos)
        if length < 8 or pos+length > 32+size:
            raise ValueError("bad load command")
        if cmd == 25 and blob[pos+8:pos+24].rstrip(b"\0") == b"__TEXT":
            count, = struct.unpack_from("<I", blob, pos+64)
            if length < 72+80*count:
                raise ValueError("bad section table")
            for i in range(count):
                s = pos+72+80*i
                if blob[s:s+16].rstrip(b"\0") == b"__text":
                    n, start = struct.unpack_from("<QI", blob, s+40)
                    if not n or start+n > len(blob):
                        raise ValueError("bad text bounds")
                    return blob[start:start+n]
        pos += length
    raise ValueError("missing text")


def decode(data):
    tasks = []
    offset = 0
    while True:
        header = list(struct.unpack_from("<7I", data, offset))
        end = header[5] or len(data)
        if end <= offset+28 or end > len(data) or end % 4:
            raise ValueError("invalid task link")
        # Observed on final dynamic-weight tasks only.
        if header[4] & 0x01000000:
            header.append(struct.unpack_from("<I", data, offset+28)[0])
        pos = offset+4*len(header)
        writes = []
        while pos < end:
            word, = struct.unpack_from("<I", data, pos)
            if not word:
                break
            count = 1+(word >> 26)
            addr = word & 0x3ffffff
            pos += 4
            if addr % 4 or pos+4*count > end:
                raise ValueError("invalid register burst")
            writes.append((addr, struct.unpack_from(f"<{count}I", data, pos)))
            pos += 4*count
        if not writes or any(data[pos:end]):
            raise ValueError("unsupported task layout")
        tasks.append(dict(header=header, writes=writes, padding=end-pos))
        if not header[5]:
            return tasks
        offset = end


def encode(tasks):
    """Reassemble task words only; does not create a loadable HWX."""
    out = bytearray()
    for task in tasks:
        words = list(task["header"])
        for addr, values in task["writes"]:
            if not 1 <= len(values) <= 64 or not 0 <= addr < 1 << 26 or addr % 4:
                raise ValueError("bad burst")
            words.append(((len(values)-1) << 26) | addr)
            words.extend(values)
        out.extend(struct.pack(f"<{len(words)}I", *words))
        out.extend(bytes(task["padding"]))
    return bytes(out)
