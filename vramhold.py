#!/usr/bin/env python3
"""vramhold - keep programs away from defective video memory.

Fills free video memory with test blocks, finds the blocks that corrupt data,
and keeps those regions allocated so the driver cannot give them to any other
program. It does not repair the card.

One file, standard library only. Needs an NVIDIA driver, not the CUDA toolkit.
Derived from vramguard (https://github.com/PSthelyBlog/vramguard), MIT.
"""

import argparse
import contextlib
import ctypes as C
import json
import os
import platform
import random
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

__version__ = "0.1.0"

MIB = 1 << 20
GIB = 1 << 30
WINDOWS = os.name == "nt"

# Exit codes. They are part of the interface: see README.
OK = 0  # scan: no fault seen; status/run: protected; hold: stopped on request
EXIT_FAULTS = 20  # scan found faults
EXIT_CLEAN = 10  # hold/status: no fault seen, so nothing is held
EXIT_COVERAGE = 11  # too little memory could be tested, or the GPU is busy
EXIT_TOO_MUCH = 12  # more memory is bad than --max-hold allows
EXIT_DRIVER = 13  # no driver, no GPU or a driver call failed
EXIT_UNPROTECTED = 14  # status/run: no live hold on this GPU
EXIT_ALREADY = 15  # hold: another hold is active on this GPU

# rounds of (random, inverted, zeros, ones) and seconds of memory traffic before reading back
MODES = {"quick": (1, 10.0), "normal": (3, 20.0), "deep": (10, 40.0)}
KINDS = ("random", "inverted", "zeros", "ones")
MAX_FAULTS_PER_READ = 256
PAGE = 4096
TAIL_BLOCK = 2 * MIB
RECHECK_SECONDS = 3.0
PAIR_SPAN = 4  # blocks per side of a stressed group

CUDA_ERROR_OUT_OF_MEMORY = 2


class HoldError(Exception):
    """An expected failure with its own exit code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class CudaError(HoldError):
    def __init__(self, func, status, name):
        super().__init__(EXIT_DRIVER, "%s: %s" % (func, name))
        self.status = status


# ---------------------------------------------------------------- GPU access


def load_library(names):
    for name in names:
        with contextlib.suppress(OSError):
            return C.CDLL(name)
    return None


class CudaDriver:
    """The CUDA driver library, before any memory or context is used."""

    def __init__(self):
        # Make indices match nvidia-smi.
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.lib = load_library(["nvcuda.dll"] if WINDOWS else ["libcuda.so.1", "libcuda.so"])
        if self.lib is None:
            raise HoldError(EXIT_DRIVER, "The NVIDIA driver library was not found. Install the NVIDIA driver; "
                            "in a container, start it with '--gpus all'.")
        self.call("cuInit", 0)

    def call(self, func, *args):
        status = getattr(self.lib, func)(*args)
        if status:
            name = C.c_char_p()
            self.lib.cuGetErrorName(status, C.byref(name))
            raise CudaError(func, status, name.value.decode() if name.value else "error %d" % status)

    def attribute(self, device, number):
        value = C.c_int()
        self.call("cuDeviceGetAttribute", C.byref(value), number, device)
        return value.value

    def gpus(self):
        count = C.c_int()
        self.call("cuDeviceGetCount", C.byref(count))
        found = []
        for index in range(count.value):
            device = C.c_int()
            self.call("cuDeviceGet", C.byref(device), index)
            name = C.create_string_buffer(256)
            self.call("cuDeviceGetName", name, len(name), device)
            raw = (C.c_ubyte * 16)()
            self.call("cuDeviceGetUuid", raw, device)
            total = C.c_size_t()
            self.call("cuDeviceTotalMem_v2", C.byref(total), device)
            h = bytes(raw).hex()
            found.append({
                "index": index,
                "name": name.value.decode(errors="replace"),
                "uuid": "GPU-%s-%s-%s-%s-%s" % (h[:8], h[8:12], h[12:16], h[16:20], h[20:]),
                "total": total.value,
                "ecc": bool(self.attribute(device, 32)),
                "integrated": bool(self.attribute(device, 18)),
            })
        return found

    def open(self, index):
        return CudaMemory(self, index)


class CudaMemory:
    """Raw memory calls on one GPU. A backend for other vendors needs these methods."""

    def __init__(self, driver, index):
        self._call = driver.call
        lib = driver.lib
        lib.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]
        lib.cuMemFree_v2.argtypes = [C.c_uint64]
        lib.cuMemAllocHost_v2.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        lib.cuMemFreeHost.argtypes = [C.c_void_p]
        lib.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]
        lib.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]
        lib.cuMemcpyDtoD_v2.argtypes = [C.c_uint64, C.c_uint64, C.c_size_t]
        lib.cuCtxSetLimit.argtypes = [C.c_int, C.c_size_t]
        device = C.c_int()
        self._call("cuDeviceGet", C.byref(device), index)
        context = C.c_void_p()
        self._call("cuDevicePrimaryCtxRetain", C.byref(context), device)
        self._call("cuCtxSetCurrent", context)
        # No kernels run here, so give back the memory reserved for their stacks.
        with contextlib.suppress(CudaError):
            self._call("cuCtxSetLimit", 1, 0)

    def mem_info(self):
        free, total = C.c_size_t(), C.c_size_t()
        self._call("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        return free.value, total.value

    def alloc(self, size):
        ptr = C.c_uint64()
        self._call("cuMemAlloc_v2", C.byref(ptr), size)
        return ptr.value

    def free(self, ptr):
        self._call("cuMemFree_v2", ptr)

    def alloc_host(self, size):
        ptr = C.c_void_p()
        self._call("cuMemAllocHost_v2", C.byref(ptr), size)
        return ptr.value

    def free_host(self, ptr):
        self._call("cuMemFreeHost", ptr)

    def upload(self, dst, src, size):
        self._call("cuMemcpyHtoD_v2", dst, src, size)

    def download(self, dst, src, size):
        self._call("cuMemcpyDtoH_v2", dst, src, size)

    def copy(self, dst, src, size):
        self._call("cuMemcpyDtoD_v2", dst, src, size)

    def sync(self):
        self._call("cuCtxSynchronize")


class ProcessInfo(C.Structure):
    _fields_ = [("pid", C.c_uint), ("used", C.c_ulonglong), ("gi", C.c_uint), ("ci", C.c_uint)]


class Monitor:
    """Temperature, driver version and GPU processes through NVML. Everything here is optional."""

    def __init__(self, uuid):
        self.device = None
        self.lib = load_library(["nvml.dll"] if WINDOWS else ["libnvidia-ml.so.1"])
        if self.lib is None:
            return
        try:
            device = C.c_void_p()
            if self.lib.nvmlInit_v2() == 0 and \
                    self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(device)) == 0:
                self.device = device
        except AttributeError:
            pass

    def temperature(self):
        value = C.c_uint()
        if self.device and self.lib.nvmlDeviceGetTemperature(self.device, 0, C.byref(value)) == 0:
            return value.value
        return None

    def driver_version(self):
        text = C.create_string_buffer(96)
        if self.device and self.lib.nvmlSystemGetDriverVersion(text, len(text)) == 0:
            return text.value.decode()
        return None

    def compute_pids(self):
        if not self.device:
            return []
        items = (ProcessInfo * 256)()
        count = C.c_uint(len(items))
        try:
            status = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.device, C.byref(count), items)
        except AttributeError:  # older driver
            return []
        return [items[i].pid for i in range(count.value) if items[i].pid != os.getpid()] if status == 0 else []


# ------------------------------------------------------------------ scanning


def size_text(n):
    return "%.2f GiB" % (n / GIB) if n >= GIB else "%.0f MiB" % (n / MIB)


def allocate_blocks(gpu, block, leave):
    """Allocate blocks until only about `leave` bytes stay free."""
    blocks = []
    while gpu.mem_info()[0] >= block + leave:
        try:
            blocks.append(gpu.alloc(block))
        except CudaError as e:
            if e.status != CUDA_ERROR_OUT_OF_MEMORY:
                raise
            break
    return blocks


def pattern_offset(index, block):
    """Shift the double-length pattern per block, so neighbours hold different data."""
    return (index * 7919 * PAGE) % block


def pattern(kind, seed, size):
    if kind == "zeros":
        return bytes(size)
    if kind == "ones":
        return b"\xff" * size
    rng = random.Random(seed)
    # A few MiB at a time: randbytes() is limited to 2**31 bits on old versions.
    data = b"".join(rng.randbytes(min(4 * MIB, size - i)) for i in range(0, size, 4 * MIB))
    return data if kind == "random" else data.translate(bytes(range(255, -1, -1)))


def differences(got, expected, limit=MAX_FAULTS_PER_READ):
    """Return (byte offset, expected word, xor) for wrong 32-bit words."""
    found = []
    for page in range(0, len(got), PAGE):
        a, b = got[page:page + PAGE], expected[page:page + PAGE]
        if a == b:
            continue
        for i, (x, y) in enumerate(zip(struct.unpack("<%dI" % (len(a) // 4), a),
                                       struct.unpack("<%dI" % (len(b) // 4), b))):
            if x != y:
                found.append((page + 4 * i, y, x ^ y))
                if len(found) >= limit:
                    return found
    return found


class Scanner:
    """Writes patterns to blocks, stresses them, reads them back and records what changed.

    The comparison runs on the CPU, so the reference data never sits in the
    memory under test.
    """

    def __init__(self, gpu, blocks, block, seed, temperature=lambda: None, load=True):
        self.gpu, self.blocks, self.block, self.seed = gpu, blocks, block, seed
        self.temperature, self.load = temperature, load
        self.sweeps = 0
        libc = C.cdll.msvcrt if WINDOWS else C.CDLL(None)
        self._memcmp = libc.memcmp
        self._memcmp.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]

    def _pairs(self):
        """Neighbouring groups of blocks as (source, copy) pairs that hold the same data."""
        for start in range(0, len(self.blocks), 2 * PAIR_SPAN):
            group = self.blocks[start:start + 2 * PAIR_SPAN]
            half = len(group) // 2
            if half:
                yield list(zip(group[:half], group[half:2 * half]))

    def _slot(self, index):
        """Pattern number of a block; both blocks of a pair share one."""
        start = index - index % (2 * PAIR_SPAN)
        half = min(2 * PAIR_SPAN, len(self.blocks) - start) // 2
        inside = index - start
        return start + (inside - half if half <= inside < 2 * half else inside)

    def _stress(self, seconds):
        """Make every part of the memory busy in turn.

        Some defects only show while memory in the same region is accessed heavily,
        so waiting, or keeping one buffer busy, misses them. Copying between blocks
        with equal contents creates that traffic without changing the test data.
        """
        end = time.monotonic() + seconds
        if self.load:
            places = list(self._pairs())
            share = seconds / max(1, len(places))
            for pairs in places:
                stop_at = time.monotonic() + share
                while time.monotonic() < stop_at:
                    for _ in range(25):
                        for a, b in pairs:
                            self.gpu.copy(b, a, self.block)
                    self.gpu.sync()
        time.sleep(max(0.0, end - time.monotonic()))

    def sweep(self, kind, dwell):
        """One write / wait / read-back pass. Returns a list of faults."""
        n, block, faults = self.sweeps, self.block, []
        self.sweeps += 1
        data = pattern(kind, self.seed + n // len(KINDS), 2 * block)
        source = back = None
        try:
            source, back = self.gpu.alloc_host(2 * block), self.gpu.alloc_host(block)
            C.memmove(source, data, len(data))
            for i, ptr in enumerate(self.blocks):
                self.gpu.upload(ptr, source + pattern_offset(self._slot(i), block), block)
            self.gpu.sync()
            self._stress(dwell)
            temperature = self.temperature()
            for i, ptr in enumerate(self.blocks):
                self.gpu.download(back, ptr, block)
                start = pattern_offset(self._slot(i), block)
                if self._memcmp(back, source + start, block) == 0:
                    continue
                for offset, want, xor in differences(C.string_at(back, block), data[start:start + block]):
                    faults.append({"sweep": n, "pattern": kind, "block": i, "offset": offset,
                                   "expected": "0x%08x" % want, "xor": "0x%08x" % xor,
                                   "temperature": temperature})
        finally:
            for ptr in (source, back):
                if ptr:
                    self.gpu.free_host(ptr)
        return faults


def groups(indices, gap=1):
    """Group sorted indices whose distance is at most `gap` into (first, last)."""
    out = []
    for i in indices:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(g) for g in out]


def plan_hold(bad, count, gap, margin):
    """Blocks to keep, given the sorted bad ones.

    A defect often covers a region of which one scan only reveals some cells.
    Bad blocks at most `gap` apart are therefore held as one solid region with
    `margin` blocks on each side. A lone bad block keeps one neighbour per side.
    """
    members = set(bad)
    keep = set()
    for first, last in groups(sorted(members), gap):
        side = margin if sum(first <= b <= last for b in members) > 1 else min(1, margin)
        keep.update(range(max(0, first - side), min(count, last + side + 1)))
    return sorted(keep)


def fault_summary(faults):
    """Statistics that help tell a fixed defect from random corruption."""
    places = {}
    for f in faults:
        places.setdefault((f["block"], f["offset"]), set()).add(f["sweep"])
    bits = {}
    for f in faults:
        bits[f["xor"]] = bits.get(f["xor"], 0) + 1
    return {
        "errors": len(faults),
        "addresses": len(places),
        "repeating_addresses": sum(len(s) > 1 for s in places.values()),
        "bad_blocks": len({f["block"] for f in faults}),
        "xor": dict(sorted(bits.items(), key=lambda kv: -kv[1])[:8]),
    }


def scan_memory(gpu, args, temperature, out):
    """Fill, test and plan. Returns (blocks, keep, report); all blocks are still allocated."""
    rounds, dwell = MODES[args.mode]
    rounds = args.rounds or rounds
    dwell = dwell if args.dwell is None else args.dwell
    block = args.block * MIB
    total = gpu.mem_info()[1]
    blocks = allocate_blocks(gpu, block, args.leave * MIB)
    tested = len(blocks) * block
    coverage = 100.0 * tested / total if total else 0.0
    out("Testing %s of %s (%.0f%%), %d sweeps." % (size_text(tested), size_text(total), coverage,
                                                   rounds * len(KINDS)))
    if not blocks:
        raise HoldError(EXIT_COVERAGE, "No free video memory to test. Close programs that use the GPU.")
    if coverage < args.min_coverage:
        raise HoldError(EXIT_COVERAGE, "Only %.0f%% of video memory is free to test, less than --min-coverage %g. "
                        "Close programs that use the GPU." % (coverage, args.min_coverage))
    if coverage < 90:
        out("Warning: memory already used by other programs cannot be tested or held.")
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    scanner = Scanner(gpu, blocks, block, seed, temperature, not args.no_load)
    faults, started, sweeps = [], time.monotonic(), rounds * len(KINDS)
    for n in range(sweeps):
        kind = KINDS[n % len(KINDS)]
        new = scanner.sweep(kind, dwell)
        faults += new
        left = (time.monotonic() - started) / (n + 1) * (sweeps - n - 1)
        heat = temperature()
        out("  sweep %d/%d %-8s %4d errors%s, about %d s left" % (
            n + 1, sweeps, kind, len(new), "" if heat is None else ", %d C" % heat, round(left)))
    bad = sorted({f["block"] for f in faults})
    keep = plan_hold(bad, len(blocks), max(1, args.gap // args.block), args.margin // args.block)
    report = {
        "version": __version__, "system": platform.system(), "machine": platform.machine(),
        "mode": args.mode, "rounds": rounds, "dwell_seconds": dwell, "seed": seed,
        "block_mib": args.block, "blocks": len(blocks), "coverage_percent": round(coverage, 1),
        "seconds": round(time.monotonic() - started, 1), "summary": fault_summary(faults),
        "hold_mib": len(keep) * args.block, "hold_regions": groups(keep), "faults": faults,
    }
    return blocks, keep, report


def explain(report, out):
    s = report["summary"]
    if not s["errors"]:
        out("No errors seen. This is not proof that the card is healthy: weak memory can fail rarely or only "
            "when hot. For a longer test use '--mode deep'.")
        return
    out("Found %d errors at %d addresses in %d of %d blocks." % (
        s["errors"], s["addresses"], s["bad_blocks"], report["blocks"]))
    out("Flipped bits: " + ", ".join("%s (%d)" % kv for kv in s["xor"].items()))
    if s["repeating_addresses"]:
        out("%d addresses failed more than once, which points to fixed defects. Holding them can work."
            % s["repeating_addresses"])
    elif report["rounds"] < 3:
        out("No address failed twice yet, which is common in a short scan. Use '--mode normal' to learn more.")
    else:
        out("No address failed twice. If a deeper scan agrees, the errors move around and holding memory "
            "will not make this card reliable.")
    out("Memory to hold: %s in %d region(s)." % (size_text(report["hold_mib"] * MIB), len(report["hold_regions"])))


# ------------------------------------------------------------------- state


def boot_id():
    with contextlib.suppress(OSError):
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    return None


def state_dirs():
    """Places a hold may have written its state, most trusted first."""
    if os.environ.get("VRAMHOLD_STATE_DIR"):
        return [os.environ["VRAMHOLD_STATE_DIR"]]
    if WINDOWS:
        return [os.path.join(tempfile.gettempdir(), "vramhold")]
    dirs = ["/run/vramhold"]
    if os.environ.get("XDG_RUNTIME_DIR"):
        dirs.append(os.path.join(os.environ["XDG_RUNTIME_DIR"], "vramhold"))
    dirs.append(os.path.join(tempfile.gettempdir(), "vramhold-%d" % os.getuid()))
    return dirs


def trusted(path):
    """Ignore state files that another normal user could have planted, unless the directory was chosen."""
    return WINDOWS or bool(os.environ.get("VRAMHOLD_STATE_DIR")) or os.stat(path).st_uid in (0, os.getuid())


def try_lock(handle, shared=False):
    try:
        if WINDOWS:
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


class State:
    """One GPU's state file plus a lock that the operating system drops when the holder dies."""

    def __init__(self, uuid):
        self.uuid, self.handle = uuid, None
        for d in state_dirs():
            try:
                os.makedirs(d, mode=0o755, exist_ok=True)
                if trusted(d) and os.access(d, os.W_OK):
                    self.path = os.path.join(d, uuid)
                    return
            except OSError:
                continue
        raise HoldError(EXIT_DRIVER, "No writable state directory. Set VRAMHOLD_STATE_DIR.")

    def acquire(self):
        self.handle = open(self.path + ".lock", "a+")
        for _ in range(20):  # a status check may hold the lock for a moment
            if try_lock(self.handle):
                return
            time.sleep(0.05)
        raise HoldError(EXIT_ALREADY, "Another vramhold is already working on this GPU.")

    def write(self, **values):
        values.update(uuid=self.uuid, pid=os.getpid(), boot=boot_id(), updated=int(time.time()))
        temporary = self.path + ".tmp"
        with open(temporary, "w") as f:
            json.dump(values, f, indent=1)
        os.replace(temporary, self.path + ".json")

    def clear(self):
        with contextlib.suppress(OSError):
            os.remove(self.path + ".json")


def read_state(uuid):
    """Return the state of the live hold on a GPU, a 'clean' result of this boot, or None."""
    for d in state_dirs():
        path = os.path.join(d, uuid)
        try:
            if not trusted(path + ".json"):
                continue
            with open(path + ".json") as f:
                state = json.load(f)
            with open(path + ".lock") as lock:
                alive = not try_lock(lock, shared=True)
        except (OSError, ValueError):
            continue
        if state.get("state") == "clean" and state.get("boot") == boot_id():
            return state
        if state.get("state") == "active" and alive:
            return state
    return None


def notify(message):
    """Tell systemd about progress; does nothing elsewhere."""
    path = os.environ.get("NOTIFY_SOCKET")
    if not path:
        return
    if path.startswith("@"):
        path = "\0" + path[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.connect(path)
        s.sendall(message.encode())


# ----------------------------------------------------------------- commands


def make_driver():
    return CudaDriver()


def choose(gpus, wanted):
    if not gpus:
        raise HoldError(EXIT_DRIVER, "No NVIDIA GPU found.")
    if wanted == "all":
        return gpus
    picked = [g for g in gpus if wanted in (str(g["index"]), g["uuid"])]
    if not picked:
        raise HoldError(EXIT_DRIVER, "No GPU '%s'. Available: %s" % (
            wanted, ", ".join("%d = %s" % (g["index"], g["name"]) for g in gpus)))
    return picked


def prepare(info, args, out):
    """Say what is about to be tested and refuse to disturb running jobs."""
    monitor = Monitor(info["uuid"])
    out("GPU %d: %s, driver %s" % (info["index"], info["name"], monitor.driver_version() or "unknown"))
    if info["integrated"]:
        raise HoldError(EXIT_DRIVER, "This GPU shares system memory; vramhold only supports dedicated video memory.")
    if info["ecc"]:
        out("This GPU has ECC enabled. NVIDIA's page retirement or row remapping is the better tool: "
            "see 'nvidia-smi -q -d ECC,PAGE_RETIREMENT,ROW_REMAPPER'.")
    holder = read_state(info["uuid"]) or {}
    pids = [p for p in monitor.compute_pids() if holder.get("state") != "active" or p != holder["pid"]]
    if pids and not args.force:
        raise HoldError(EXIT_COVERAGE, "The GPU is in use by process %s. The test needs the free memory, so those "
                        "programs could run out. Stop them first, or use --force." % ", ".join(map(str, pids)))
    return monitor


def scan_one(driver, info, args, out):
    monitor = prepare(info, args, out)
    gpu = driver.open(info["index"])
    blocks, _, report = scan_memory(gpu, args, monitor.temperature, out)
    for ptr in blocks:
        gpu.free(ptr)
    explain(report, out)
    report.update(gpu=info["name"], driver=monitor.driver_version(),
                  uuid=info["uuid"] if args.show_uuid else "hidden")
    return report


def cmd_scan(args, out):
    driver = make_driver()
    reports = []
    for info in choose(driver.gpus(), args.gpu):
        if (read_state(info["uuid"]) or {}).get("state") == "active":
            out("Note: vramhold already holds memory on GPU %d; only the rest is tested." % info["index"])
        reports.append(scan_one(driver, info, args, out))
    if args.json:
        print(json.dumps(reports, indent=1))
    found = any(r["summary"]["errors"] for r in reports)
    if found:
        out("Next: 'vramhold hold' keeps the bad memory reserved while it runs; "
            "'vramhold install' does that at every boot.")
    return EXIT_FAULTS if found else OK


def hold_one(driver, info, args, out):
    current = read_state(info["uuid"])
    if current and current["state"] == "active":
        raise HoldError(EXIT_ALREADY, "Memory on this GPU is already held by process %s." % current["pid"])
    state = State(info["uuid"])
    state.acquire()
    state.clear()
    monitor = prepare(info, args, out)
    gpu = driver.open(info["index"])
    blocks, keep, report = scan_memory(gpu, args, monitor.temperature, out)
    explain(report, out)
    facts = {"gpu": info["name"], "coverage_percent": report["coverage_percent"], "mode": args.mode,
             "errors": report["summary"]["errors"], "scanned": int(time.time())}
    if not keep:
        state.write(state="clean", held_mib=0, **facts)
        notify("READY=1\nSTATUS=No faulty video memory seen; holding nothing")
        return EXIT_CLEAN
    size, total = len(keep) * args.block * MIB, gpu.mem_info()[1]
    if size > total * args.max_hold / 100:
        raise HoldError(EXIT_TOO_MUCH, "%s would have to be held, more than --max-hold %g%%. Nothing is held: this "
                        "much failing memory usually means the card, its power or its cooling needs attention."
                        % (size_text(size), args.max_hold))
    # A region that reaches the last block probably continues into the memory that
    # was left free during the test. Take that too, before anything is released.
    tail = allocate_blocks(gpu, TAIL_BLOCK, 0) if keep[-1] == len(blocks) - 1 else []
    kept = set(keep)
    for i, ptr in enumerate(blocks):
        if i not in kept:
            gpu.free(ptr)
    held = [blocks[i] for i in keep]
    size += len(tail) * TAIL_BLOCK
    facts["held_mib"] = size // MIB
    state.write(state="active", rechecks=0, last_reproduced=None, **facts)
    out("Holding %s. Other programs cannot get this memory while vramhold runs." % size_text(size))
    notify("READY=1\nSTATUS=Holding %s of faulty video memory" % size_text(size))
    try:
        watch(gpu, held, args, monitor, state, facts, report["seed"], out)
    finally:
        state.clear()


def watch(gpu, held, args, monitor, state, facts, seed, out):
    """Hold until stopped, and now and then check that the held memory is still the faulty memory."""
    scanner = Scanner(gpu, held, args.block * MIB, seed, monitor.temperature, not args.no_load)
    rechecks, last = 0, None
    due = time.monotonic() + args.recheck * 60
    while True:
        time.sleep(1)
        if not args.recheck or time.monotonic() < due:
            continue
        found = sum(len(scanner.sweep(kind, RECHECK_SECONDS)) for kind in KINDS)
        rechecks += 1
        if found:
            last = int(time.time())
        out("Recheck: %d errors inside the held memory%s." % (
            found, "" if found else "; a single quiet check is normal for rare faults"))
        state.write(state="active", rechecks=rechecks, last_reproduced=last, **facts)
        due = time.monotonic() + args.recheck * 60


def cmd_hold(args, out):
    driver = make_driver()
    picked = choose(driver.gpus(), args.gpu)
    if len(picked) == 1:
        return hold_one(driver, picked[0], args, out)
    return hold_many(picked, args, out)


def hold_many(picked, args, out):
    """One child per GPU, so a problem on one card does not release another card's memory."""
    env = {k: v for k, v in os.environ.items() if k != "NOTIFY_SOCKET"}
    options = ["--gpu", None] + scan_options(args) + ["--recheck", str(args.recheck)]
    children = {}
    for g in picked:
        options[1] = g["uuid"]
        children[g["uuid"]] = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "hold"] + options, env=env)
    announced = False
    try:
        while True:
            codes = {u: p.poll() for u, p in children.items()}
            if not announced and all(c is not None or (read_state(u) or {}).get("state") == "active"
                                     for u, c in codes.items()):
                notify("READY=1\nSTATUS=See 'vramhold status'")
                announced = True
            if all(c is not None for c in codes.values()):
                bad = [c for c in codes.values() if c not in (OK, EXIT_CLEAN)]
                return bad[0] if bad else EXIT_CLEAN
            time.sleep(1)
    finally:
        for p in children.values():
            if p.poll() is None:
                p.terminate()
        for p in children.values():
            p.wait()


def protection(gpus):
    """Worst state over the given GPUs, with one line of text per GPU."""
    code, lines, states = OK, [], []
    for g in gpus:
        s = read_state(g["uuid"])
        if s is None:
            code, text = EXIT_UNPROTECTED, "NOT PROTECTED: no vramhold is running for it"
        elif s["state"] == "clean":
            code = code or EXIT_CLEAN
            text = "no fault seen since boot, nothing held"
        else:
            text = "protected, holding %s (process %s)" % (size_text(s["held_mib"] * MIB), s["pid"])
            if s["rechecks"]:
                seen = s["last_reproduced"]
                text += "; fault last seen in it %s" % (
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(seen)) if seen else
                    "during the first scan only")
        lines.append("GPU %d %s: %s" % (g["index"], g["name"], text))
        states.append({"index": g["index"], "name": g["name"], "state": s["state"] if s else "unprotected",
                       "held_mib": s["held_mib"] if s else 0})
    return code, lines, states


def cmd_status(args, out):
    code, lines, states = protection(choose(make_driver().gpus(), args.gpu))
    if args.json:
        print(json.dumps(states, indent=1))
    else:
        print("\n".join(lines))
    return code


def cmd_run(args, out):
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise HoldError(2, "Give a command: vramhold run -- python train.py")
    gpus = choose(make_driver().gpus(), args.gpu)
    accepted = (OK, EXIT_CLEAN) if args.allow_clean else (OK,)
    end = time.monotonic() + args.wait
    while True:
        code, lines, _ = protection(gpus)
        if code in accepted:
            break
        if time.monotonic() >= end:
            out("\n".join(lines))
            out("Command not started." + (" Use --allow-clean to accept a card without known faults."
                                          if code == EXIT_CLEAN else " Start 'vramhold hold' first."))
            return code
        time.sleep(1)
    if WINDOWS:
        return subprocess.call(command)
    try:
        os.execvp(command[0], command)
    except OSError as e:
        raise HoldError(127, "Cannot start %s: %s" % (command[0], e.strerror)) from e


# ------------------------------------------------------------------ service

UNIT = """[Unit]
Description=Hold faulty video memory so nothing else uses it
{order}
[Service]
Type=notify
ExecStart={command}
# {clean} = no fault seen. The search can take a while on a large card.
SuccessExitStatus={clean}
TimeoutStartSec=3600
# After a crash other programs may already own the faulty memory, and a new scan
# could not reach it. Free the GPU, then start the service again.
Restart=no

[Install]
WantedBy={target}
"""


def scan_options(args):
    """Rebuild the command line options that change how a scan behaves."""
    options = ["--mode", args.mode]
    for name in ("block", "leave", "gap", "margin", "max_hold", "min_coverage", "rounds", "dwell", "seed"):
        value = getattr(args, name)
        if value is not None:
            options += ["--" + name.replace("_", "-"), "%s" % value]
    return options + ["--" + n.replace("_", "-") for n in ("no_load", "force") if getattr(args, n)]


def service_paths(user):
    home = os.path.expanduser("~")
    if user:
        return (os.path.join(home, ".local/share/vramhold/vramhold.py"),
                os.path.join(home, ".config/systemd/user/vramhold.service"))
    return "/usr/local/lib/vramhold/vramhold.py", "/etc/systemd/system/vramhold.service"


def unit_text(args, program):
    # The system Python outlives virtual environments.
    python = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else os.path.realpath(sys.executable)
    command = [python, program, "hold", "--gpu", args.gpu] + scan_options(args) + ["--recheck", str(args.recheck)]
    order = "" if args.user else "After=nvidia-persistenced.service systemd-modules-load.service\n" \
        "Before=display-manager.service%s\n" % (" docker.service" if args.before_docker else "")
    return UNIT.format(command=" ".join('"%s"' % c if " " in c else c for c in command).replace("%", "%%"),
                       order=order, clean=EXIT_CLEAN, target="default.target" if args.user else "multi-user.target")


def need_systemd(args):
    if not sys.platform.startswith("linux") or not shutil.which("systemctl"):
        raise HoldError(2, "install needs Linux with systemd. Elsewhere, start 'vramhold hold' from your own "
                        "startup system, before other GPU programs.")
    if not args.user and os.getuid() != 0:
        raise HoldError(2, "A system service needs root. Run it with sudo, or use --user to install it for "
                        "your account only.")


def systemctl(args, *command):
    subprocess.run(["systemctl"] + (["--user"] if args.user else []) + list(command), check=True)


def cmd_install(args, out):
    program, unit = service_paths(args.user)
    text = unit_text(args, program)
    if args.dry_run:
        print("# %s\n%s" % (unit, text))
        return OK
    need_systemd(args)
    for path in (program, unit):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.realpath(__file__) != os.path.realpath(program):
        shutil.copyfile(os.path.realpath(__file__), program)
    with open(unit, "w") as f:
        f.write(text)
    systemctl(args, "daemon-reload")
    systemctl(args, "enable", "vramhold.service")
    scope = "--user " if args.user else ""
    out("Installed %s. It starts at the next %s. To start it now, free the GPU and run:\n"
        "  systemctl %sstart vramhold" % (unit, "login" if args.user else "boot", scope))
    if args.user:
        out("To start it at boot without logging in: loginctl enable-linger")
    return OK


def cmd_uninstall(args, out):
    need_systemd(args)
    program, unit = service_paths(args.user)
    if not os.path.exists(unit):
        out("Not installed.")
        return OK
    systemctl(args, "disable", "--now", "vramhold.service")
    os.remove(unit)
    with contextlib.suppress(OSError):
        os.remove(program)
        os.rmdir(os.path.dirname(program))
    systemctl(args, "daemon-reload")
    out("Removed. The faulty memory is available to programs again.")
    return OK


# -------------------------------------------------------------- command line


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def not_negative(text):
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def build_parser():
    gpu = argparse.ArgumentParser(add_help=False)
    gpu.add_argument("--gpu", default="all", metavar="ID", help="index as in nvidia-smi, UUID, or 'all' (default)")

    scan = argparse.ArgumentParser(add_help=False)
    scan.add_argument("--mode", choices=list(MODES), default="normal", help="how thorough to be (default: normal)")
    scan.add_argument("--force", action="store_true", help="test even if other programs are using the GPU")
    fine = scan.add_argument_group("fine tuning (rarely needed)")
    fine.add_argument("--rounds", type=positive, metavar="N", help="rounds of 4 sweeps; overrides --mode")
    fine.add_argument("--dwell", type=not_negative, metavar="S", help="seconds of traffic per sweep; overrides --mode")
    fine.add_argument("--block", type=positive, default=8, metavar="MIB", help="block size (default: 8)")
    fine.add_argument("--leave", type=positive, default=128, metavar="MIB",
                      help="memory left free during the test (default: 128)")
    fine.add_argument("--gap", type=positive, default=256, metavar="MIB",
                      help="join bad blocks this close into one region (default: 256)")
    fine.add_argument("--margin", type=int, default=64, metavar="MIB",
                      help="extra memory held on each side of a region (default: 64)")
    fine.add_argument("--max-hold", type=not_negative, default=15, metavar="PCT",
                      help="hold nothing if more than this is bad (default: 15%%)")
    fine.add_argument("--min-coverage", type=not_negative, default=0, metavar="PCT",
                      help="fail if less memory than this can be tested (default: 0)")
    fine.add_argument("--no-load", action="store_true", help="only wait instead of creating memory traffic")
    fine.add_argument("--seed", type=int, help="repeat a scan with the same data")

    hold = argparse.ArgumentParser(add_help=False)
    hold.add_argument("--recheck", type=not_negative, default=0, metavar="MIN",
                      help="diagnosis only: test the held memory every MIN minutes. This traffic can corrupt "
                      "memory of other programs (default: 0 = never)")

    p = argparse.ArgumentParser(prog="vramhold", description="Find faulty video memory and keep programs away from it. "
                                "Without a command: a quick scan.")
    p.add_argument("--version", action="version", version="vramhold " + __version__)
    sub = p.add_subparsers(dest="action", metavar="COMMAND")

    s = sub.add_parser("scan", parents=[gpu, scan], help="test free video memory and report")
    s.add_argument("--json", action="store_true", help="print a report for scripts or bug reports")
    s.add_argument("--show-uuid", action="store_true", help="include the GPU's UUID in the report")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("hold", parents=[gpu, scan, hold], help="test, then hold faulty memory until stopped")
    s.set_defaults(func=cmd_hold)

    s = sub.add_parser("status", parents=[gpu], help="is faulty memory being held?")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("run", parents=[gpu], help="start a command only if the GPU is protected")
    s.add_argument("--wait", type=not_negative, default=0, metavar="S", help="wait this long for protection")
    s.add_argument("--allow-clean", action="store_true", help="also accept a GPU where no fault was seen")
    s.add_argument("command", nargs=argparse.REMAINDER, metavar="-- CMD")
    s.set_defaults(func=cmd_run)

    for name, func, text in (("install", cmd_install, "hold faulty memory at every boot (Linux, systemd)"),
                             ("uninstall", cmd_uninstall, "remove the boot service")):
        s = sub.add_parser(name, parents=[gpu, scan, hold] if name == "install" else [], help=text)
        s.add_argument("--user", action="store_true", help="for your account only, without root")
        if name == "install":
            s.add_argument("--dry-run", action="store_true", help="only print the service file")
            s.add_argument("--before-docker", action="store_true", help="delay Docker until the scan is done")
        s.set_defaults(func=func)
    return p


def stop(_signal, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv or ["scan", "--mode", "quick"])
    if not hasattr(args, "func"):
        build_parser().print_help()
        return 2
    signal.signal(signal.SIGTERM, stop)
    stream = sys.stderr if getattr(args, "json", False) else sys.stdout

    def out(text):
        print(text, file=stream, flush=True)

    try:
        return args.func(args, out)
    except KeyboardInterrupt:
        out("Stopped.")
        return OK if args.action == "hold" else 130
    except HoldError as e:
        print("vramhold: %s" % e, file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
