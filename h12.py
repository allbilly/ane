"""Offline H12 Espresso projection task decoder. Unknown fields stay raw."""
import struct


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
