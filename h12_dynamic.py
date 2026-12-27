"""Offline H12 FP16 dynamic matmul task synthesis. No compiler or HWX input."""
from h12 import encode

SHAPES = ((576, 576), (192, 576), (1536, 576), (576, 1536))


def dynamic(m, n, k):
    if m not in (32, 128) or (n, k) not in SHAPES:
        raise ValueError("unsupported H12 schedule")
    wide, small = m == 128, n == 192
    copy_out = wide and not small
    rhs, lhs, result = 2*n*k, 2*m*k, 2*m*n
    # Scratch allocation: two alternating RHS buffers, plus a third
    # workspace. Wide schedules put the final RHS at zero and pack
    # the larger of the other two tensors immediately after it.
    xbase = rhs + (result if copy_out and n > k else 0) if wide else 2*rhs
    ybase = rhs + (lhs if n <= k else 0) if copy_out else 0
    scratch = []

    def stage(width, height, cin, cout, flags, read, local, write, mask, kernel=None):
        shape = width | height << 16
        bursts = []
        for lane in range(8):
            if kernel is None:
                values = (0x2000, 0, 64)
            elif lane*8 < cout:
                size = 16*k
                values = (0xc001, kernel + lane*size, size)
            else:
                values = (0xc000, 0, 64)
            bursts.append((0x18800 + lane*128, values))
        mm = kernel is not None
        bursts.extend([
            (0, (shape, 0x22, cin, cout, shape, 0x50053041 if mm else 0x50050041,
                 0x10001 if mm else 0x14001, min(height, 2048), flags, 0x100000, 0)),
            (0xc800, (*read, 0x1002031, 0, 0, 0, 0)),
            (0x4800, (0, local[0], 0, *local[1:])),
            (0x8800, (0x82, 0x1c00 if mm else 0x1c0c, 0, 0, 0x3c00)),
            (0x10800, write),
        ])
        scratch.append((bursts, mask, mm))

    # Factor the RHS transpose into radix-8 and radix-3 passes.
    src = 0
    for i in range(2):
        dst = rhs if bool(i) != (small and not wide) else 0
        w = k * 8**i
        stage(w, n*k//(8*w), 8, 8, 0x4190000 if not i and k == 576 else 0x4180000,
              (0x1cec001 if i else 0xce2001, src, 2*w, rhs//8),
              (0x172, 256, 2048, 0x87a, n*(32 if i else 256), 0, 0),
              (0x400f001, dst, 16*w, rhs, 0x8302031), 0xff8bb0 if i else 0xff8be0)
        src = dst

    def transpose(w, c, dst, final):
        nonlocal src
        h = n*k//(w*c)
        tile = 128 if w == 64 or k == 1536 else 256
        if c == 8:
            flags, mode, span, tail = 0x4190000, 0x84a, rhs, 0
        else:
            flags = 0x4111100 if k == 1536 else 0x4100000 if w == 512 else 0x4110000
            mode = 0x372 if (final and (wide != small)) else 0x342
            tail = 128 if k == 1536 else 256
            span = min(2*w, tail)*c*min(h, 2048)
        stage(w, h, c, c, flags, (0x1cec001, src, 2*w, rhs//c),
              (0x172, tile, tile*c, mode, span, tail, tail*c),
              (0x400f001 if c == 8 else 0xf001, dst, 2*w*c, rhs,
               0x8302031 if c == 8 else 0x3302031), 0xff8bb0 if c == 8 else 0xf8bb0)
        src = dst

    if not small:
        transpose(64, n//192, 2*rhs if wide else 0, False)
    if wide:
        transpose(n//3, 3, 0, True)
    x_task = len(scratch)
    stage(k, 1, m, m, 0x4180000, (0xce2001, 0, lhs, 2*k),
          (0x152 if copy_out else 0x172, 256, 256*m,
           0x85a if copy_out else 0x86a if small and not wide else 0x87a, 256*m, 0, 0),
          (0x400f001, xbase, 16*k, 16*k, 0x8302031), 0xff8bc0)
    if not wide:
        transpose(n//3, 3, rhs, True)

    # Emit the high half first. Each active lane reads eight FP16 rows.
    for start in reversed(range(0, m, 64)):
        if copy_out:
            modes = (0x172, 0x17a) if start else (0x152, 0x16a)
            mask = 0x8bbb
        elif wide:
            modes = (0x172, 0x14a if start else 0x17a)
            mask = 0x8dbb if start else 0x0dbb
        else:
            modes = (0x152, 0x15a) if small else (0x172, 0x17a)
            mask = 0x0dbb
        lanes = min(m, 64)//8
        mask |= ((1 << lanes)-1) << 16
        read = 0xcec001 | (0x1000000 if start or not wide else 0)
        if start:
            read |= 0x202000
        stage(n, 1, k, lanes*8, 0x4000000 | ((lanes.bit_length()-1) << 19),
              (read, src, 2*n, 2*n),
              (modes[0], 256, 256*k, modes[1], 256*k, 0, 0),
              (0x400f001 if copy_out else 0x4003001, ybase+2*n*start,
               2*n if copy_out else result, 2*n, 0x1302031), mask, xbase+2*k*start)
    if copy_out:
        stage(n, m, 1, 1, 0x4010000 if n == 576 else 0x4000000,
              (0x1cec001, ybase, 2*n, 2*n), (0x172, 256, 256, 0x17a, 32768, 0, 0),
              (0x4003001, 0, 2*n, result, 0x1302031), 0x10db0)

    tasks = []
    for i, (writes, mask, mm) in enumerate(scratch):
        last = i == len(scratch)-1
        link = 0x9800 if not i or (last and i%2) else 0x800 if i%2 else 0x9000
        header = [i | ((3 if last else int(i != 0)) << 24),
                  0 if last else (82 + scratch[i+1][2]) << 16,
                  0x2022 if last else 0x2000 if i else 0x2008,
                  (0x1c00 if mm else 0) | (0x6a if last else 0 if i else 0x68),
                  0x30000000 | (mm << 24) | link, 0 if last else (i+1)*512, mask]
        if mm:
            header.append(x_task)
        tasks.append(dict(header=header, writes=writes, padding=0 if last else 180-4*mm))
    return encode(tasks)
