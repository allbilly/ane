"""Offline H12 dynamic projection HWX writer (legacy Espresso layout)."""
from pathlib import Path
from struct import pack, pack_into, unpack_from

from h12_dynamic import dynamic

PAGE = 16384
BASE = 0x30000000


def align(value, unit=PAGE):
    return (value + unit - 1) // unit * unit


def command(kind, payload):
    size = align(8 + len(payload), 8)
    return pack("<II", kind, size) + payload.ljust(size-8, b"\0")


def segment(name, addr, size, prot, sections=(), fileoff=0):
    head = pack("<16s4Q4I", name, addr, size, fileoff, size if fileoff else 0,
                prot, prot, len(sections), 6 if name == b"__FVMLIB" else 4)
    return command(25, head + b"".join(
        pack("<16s16sQQ8I", label, name, addr+delta, length,
             fileoff+delta if fileoff else 0, power, 0, 0, flags, 0, 0, 0)
        for label, delta, length, power, flags in sections))


def state(words, strings):
    # Offsets in this table are 32-bit word indices including the command.
    body = bytearray(4*(words[3]+2))
    for idx, value in words.items():
        pack_into("<I", body, 4*(idx-2), value)
    return command(4, body + strings)


def port(name, h, w):
    size = 2*h*w
    output = name == b"product"
    symbol = name + (b"@output" if output else b"")
    return state({2:3, 3:0x34a, 4:3, 5:2 if output else 1, 6:0xd38,
                  8:0xd3c, 9:5, 10:1, 11:1, 12:h, 13:w, 14:1,
                  20:size, 22:size, 24:2*w, 26:2, 28:size, 30:1,
                  31:0xd3d+len(symbol), 32:size}, b"net\0"+symbol+b"\0"+name+b"\0")


def symbols(ports, addresses, offset):
    strings = bytearray(b"\0")
    entries = bytearray()

    def add(label, kind, section=0, desc=0, value=0):
        entries.extend(pack("<IBBHQ", len(strings), kind, section, desc, value))
        strings.extend(label+b"\0")

    for i in (1, 0, 2):
        add(ports[i][0], 15, i+2, value=addresses[i])
    # Legacy debugger's type vocabulary, including its nonstandard ranges.
    types = ("void=1 int8=r2;0;127 uint8=r1;0;255 int16=r1;-32768;32767 "
             "float16=r1;2;0 float=r1;4;0 raw10=r1;-512;511 lut= uint4=r1;0;15 "
             "uint6=r1;0;63 uint1=r1;0,1 uint2=r1;0;3 packed10=r1;-512;511 "
             "y10=r1;-512;511 uint16=r1;0;65535 e4m3=r1;1;0 "
             "int32=r1;-2147483648;2147483647 uint32=r1;0;4294967295 "
             "int64=r1;-9223372036854775808;9223372036854775807 "
             "uint64=r1;0;18446744073709551615 raw12=r1;-512;511 "
             "y12=r1;-512;511 int4=r1;-8;7")
    for i, item in enumerate(types.split(), 1):
        name, spec = item.split("=")
        add(f"{name}:t{i}={spec}".encode(), 128)
    for i, (name, h, w) in enumerate(ports):
        tid = 24+5*i
        label = name.decode()+f":t{tid}="
        for j, (dim, stride, axis) in enumerate(zip((1,1,h,w), (2*h*w,2*h*w,2*w,2), "nchw")):
            label += f"ar1;0;{dim};{tid+j+1}=s{stride}{axis}:"
        add((label+"5").encode(), 32, desc=2 if i == 2 else tid)
    return command(2, pack("<4I", offset, len(entries)//16, offset+len(entries),
                           len(strings))), entries+strings


def image(m, n, k, diagnostics=b""):
    """Build a complete image. Optional LC_IDENT bytes are non-runtime provenance."""
    code = dynamic(m, n, k)
    tasks = (len(code)+511)//512
    ports = [(b"lhs", m, k), (b"product", m, n), (b"rhs", n, k)]
    rhs, lhs = 2*n*k, 2*m*k
    bss = 2*rhs + (lhs if m == 32 else 0 if n == 192 else rhs)
    commands = [segment(b"__PAGEZERO", 0, PAGE, 0),
                segment(b"__DATA", BASE, align(bss), 3, [(b"__bss", 0, bss, 6, 37)])]
    addr = BASE + align(bss)
    addresses = []
    for name, h, w in ports:
        output = name == b"product"
        size = 2*h*w
        addresses.append(addr)
        commands.append(segment(b"__FVMLIB", addr, align(size), 2 if output else 1,
                                [(b"__data" if output else b"__const", 0, size, 14,
                                  35 if output else 33)]))
        addr += align(size)
    const = align(len(code), 64)
    commands.append(segment(b"__TEXT", addr, 2*PAGE, 5,
                            [(b"__text", 0, len(code), 14, 40),
                             (b"__const", const, PAGE, 6, 38)], 2*PAGE))
    for (name, _, _), address in zip(ports, addresses):
        commands.append(command(0x40, pack("<QQ", 24, address)+name+b"\0"))
    # Empirical resource field; the wide expansion has a distinct allocation.
    resource = 0x1f2000 if (m, n, k) == (128, 1536, 576) else rhs+lhs
    commands.append(state({2:1, 3:0x21a, 4:addr, 6:addr+const, 10:BASE,
                           12:addresses[0], 14:addresses[1], 16:addresses[2],
                           0x204:addr, 0x206:82, 0x207:tasks, 0x209:255, 0x20f:0x878,
                           0x212:resource, 0x214:10 if m == 32 else 13, 0x216:tasks+3,
                           0x218:1, 0x21a:9, 0x21b:8}, b"net\0"))
    for i in (0, 2, 1):
        commands.append(port(*ports[i]))
    commands.append(command(8, diagnostics or b"FreeANE offline H12 projection\n\0"))
    commands.append(command(0x31, pack("<16sQQI", b"rt.version", 40, 4, 0x10001)))
    sym, tables = symbols(ports, addresses, 32+sum(map(len, commands))+24)
    commands.append(sym)
    body = b"".join(commands)
    header = pack("<8I", 0xbeefface, 128, 3, 2, len(commands), len(body), 0x200000, 0)
    if len(header+body+tables) > 2*PAGE:
        raise ValueError("metadata exceeds two pages")
    return (header+body+tables).ljust(2*PAGE, b"\0")+code.ljust(2*PAGE, b"\0")


def ident(blob):
    pos = 32
    for _ in range(unpack_from("<I", blob, 16)[0]):
        kind, size = unpack_from("<II", blob, pos)
        if size < 8 or pos+size > len(blob):
            raise ValueError("invalid command")
        if kind == 8:
            return blob[pos+8:pos+size]
        pos += size
    raise ValueError("missing compiler diagnostics")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("m", "n", "k"):
        parser.add_argument(arg, type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = image(args.m, args.n, args.k)
    with args.output.open("xb") as stream:
        stream.write(data)
