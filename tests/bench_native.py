"""Run python tests/bench_native.py <release DLL or dylib> for each revision."""
import ctypes as c
import json
import statistics
import sys
import time
import struct
import tempfile
from pathlib import Path

lib = c.CDLL(sys.argv[1])
ptr = c.c_void_p


def bind(name, result, *args):
    f = getattr(lib, "anomaslice_" + name)
    f.restype, f.argtypes = result, args
    return f


engine = bind("engine_new", ptr, c.c_uint64)(0)
action = bind("mask_action_json", ptr, ptr, c.c_char_p)
release = bind("string_free", None, ptr)
overlay = bind("mask_overlay_bgra8", ptr, ptr, c.c_char_p, c.c_uint64, c.c_uint8, ptr)
free = bind("buffer_free", None, ptr)


def edit(op, i=0):
    req = dict(action=op, image_path="bench.png", width=5200, height=5200,
               stride=128, cell_index=i, value=255)
    p = action(engine, json.dumps(req).encode())
    try:
        result = json.loads(c.string_at(p))
        assert result["ok"], result
        return result
    finally:
        release(p)


def draw(i):
    p = overlay(engine, b"bench.png", 4096, 127, None)
    assert p
    free(p)


def measure(name, task, n):
    times = []
    for i in range(n):
        start = time.perf_counter_ns()
        task(i)
        times.append((time.perf_counter_ns() - start) / 1e6)
    print(name, n, "median ms", round(statistics.median(times), 5),
          "mean ms", round(statistics.mean(times), 5))


try:
    edit("init")
    edit("fill_cell", 100)
    measure("fill_cell", lambda i: edit("fill_cell", i), 48)
    measure("grid_info", lambda i: edit("grid_info", i), 48)
    measure("overlay", draw, 12)
    measure("fill + overlay", lambda i: (edit("fill_cell", i + 50), draw(i)), 12)
    held = [overlay(engine, b"bench.png", 4096, 127, None)]

    def retain_previous(i):
        edit("fill_cell", i + 101)
        new = overlay(engine, b"bench.png", 4096, 127, None)
        assert new
        free(held[0])
        held[0] = new

    measure("fill + overlay (previous retained)", retain_previous, 12)
    free(held[0])
finally:
    bind("engine_free", None, ptr)(engine)


# Fresh engine each time, warm filesystem cache. Hash the first output outside the timer.
decode = bind("decode_overview_bgra8", ptr, ptr, c.c_char_p, c.c_uint64, ptr)
destroy = bind("engine_free", None, ptr)
with tempfile.TemporaryDirectory() as directory:
    bmp = Path(directory) / "frame.bmp"
    size = 5200
    length = size * size * 3
    with bmp.open("wb") as f:
        f.write(struct.pack("<2sIHHIIiiHHIIiiII", b"BM", length + 54, 0, 0, 54,
                            40, size, size, 1, 24, 0, length, 0, 0, 0, 0))
        for i in range(size):
            f.write(bytes([i % 256, 92, 167]) * size)
    times = []
    for i in range(5):
        engine = bind("engine_new", ptr, c.c_uint64)(0)
        start = time.perf_counter_ns()
        buffer = decode(engine, str(bmp).encode(), 4096, None)
        times.append((time.perf_counter_ns() - start) / 1e6)
        assert buffer
        data, count = (c.c_size_t * 2).from_address(buffer)
        assert count == 4096 * 4096 * 4
        if i == 0:
            import hashlib
            print("overview SHA256", hashlib.sha256(c.string_at(data, count)).hexdigest())
        free(buffer)
        destroy(engine)
    print("BMP decode + overview 5 median ms", round(statistics.median(times), 3))
