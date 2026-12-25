"""Tests with a fake GPU: no NVIDIA card, driver or root needed."""

import contextlib
import ctypes as C
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vramhold as v  # noqa: E402

MIB = v.MIB


def gpu_info(index=0, **changes):
    info = {"index": index, "name": "Fake GPU", "uuid": "GPU-%d" % index, "total": 0, "ecc": False,
            "integrated": False}
    info.update(changes)
    return info


class FakeMemory:
    """Physical slots of 1 MiB. Slots in `bad` flip one bit on read; the lowest free slot is given out first."""

    def __init__(self, slots, bad=(), flaky=None):
        self.slots, self.bad, self.flaky = slots, set(bad), flaky
        self.used, self.host, self.reads = {}, {}, 0

    def mem_info(self):
        return (self.slots - len(self.used)) * MIB, self.slots * MIB

    def alloc(self, size):
        slot = next((s for s in range(self.slots) if s not in self.used), None)
        if slot is None or size != MIB:
            raise v.CudaError("cuMemAlloc_v2", v.CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY")
        self.used[slot] = b""
        return slot + 1000

    def free(self, ptr):
        del self.used[ptr - 1000]

    def alloc_host(self, size):
        buffer = C.create_string_buffer(size)
        self.host[C.addressof(buffer)] = buffer
        return C.addressof(buffer)

    def free_host(self, ptr):
        del self.host[ptr]

    def upload(self, dst, src, size):
        self.used[dst - 1000] = C.string_at(src, size)

    def download(self, dst, src, size):
        slot, data = src - 1000, bytearray(self.used[src - 1000])
        self.reads += 1
        if slot in self.bad and (self.flaky is None or self.flaky(slot, self.reads)):
            data[4100] ^= 0x20
        C.memmove(dst, bytes(data), size)

    def copy(self, dst, src, size):
        self.used[dst - 1000] = self.used[src - 1000]
        self.copied = getattr(self, "copied", set()) | {dst - 1000, src - 1000}

    def sync(self):
        pass


class FakeDriver:
    def __init__(self, memories, infos=None):
        self.memories = memories
        self.infos = infos or [gpu_info(i) for i in range(len(memories))]

    def gpus(self):
        return self.infos

    def open(self, index):
        return self.memories[index]


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name
        env = mock.patch.dict(os.environ, {"VRAMHOLD_STATE_DIR": d.name})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("NOTIFY_SOCKET", None)

    def run_cli(self, driver, *argv, pids=(), watch=None):
        out, err = io.StringIO(), io.StringIO()
        monitor = mock.Mock()
        monitor.compute_pids.return_value = list(pids)
        monitor.temperature.return_value = 60
        monitor.driver_version.return_value = "1.0"
        with mock.patch.object(v, "make_driver", return_value=driver), \
                mock.patch.object(v, "Monitor", return_value=monitor), \
                mock.patch.object(v, "watch", watch or mock.Mock(side_effect=KeyboardInterrupt)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = v.main(list(argv))
        return code, out.getvalue(), err.getvalue()


SMALL = ["--block", "1", "--leave", "2", "--rounds", "1", "--dwell", "0", "--gap", "3", "--margin", "2"]


class ScanTest(Base):
    def test_clean_card_is_not_called_healthy(self):
        code, out, _ = self.run_cli(FakeDriver([FakeMemory(40)]), "scan", *SMALL)
        self.assertEqual(code, v.OK)
        self.assertIn("not proof", out)

    def test_faults_are_located_exactly(self):
        code, out, _ = self.run_cli(FakeDriver([FakeMemory(60, {20})]), "scan", "--json", *SMALL)
        report = json.loads(out)[0]
        self.assertEqual(code, v.EXIT_FAULTS)
        self.assertEqual({(f["block"], f["offset"], f["xor"]) for f in report["faults"]},
                         {(20, 4100, "0x00000020")})
        self.assertEqual(report["summary"]["repeating_addresses"], 1)
        self.assertEqual(report["uuid"], "hidden")

    def test_everything_is_freed_after_a_scan(self):
        memory = FakeMemory(40, {3})
        self.run_cli(FakeDriver([memory]), "scan", *SMALL)
        self.assertEqual((memory.used, memory.host), ({}, {}))

    def test_busy_gpu_is_refused_unless_forced(self):
        driver = FakeDriver([FakeMemory(40)])
        self.assertEqual(self.run_cli(driver, "scan", *SMALL, pids=[7])[0], v.EXIT_COVERAGE)
        self.assertEqual(self.run_cli(driver, "scan", "--force", *SMALL, pids=[7])[0], v.OK)

    def test_min_coverage(self):
        memory = FakeMemory(40)
        for _ in range(20):
            memory.alloc(MIB)
        code, _, err = self.run_cli(FakeDriver([memory]), "scan", "--min-coverage", "80", *SMALL)
        self.assertEqual(code, v.EXIT_COVERAGE)
        self.assertIn("less than", err)

    def test_unknown_gpu_and_integrated_gpu(self):
        self.assertEqual(self.run_cli(FakeDriver([FakeMemory(9)]), "scan", "--gpu", "5")[0], v.EXIT_DRIVER)
        shared = FakeDriver([FakeMemory(9)], [gpu_info(integrated=True)])
        self.assertEqual(self.run_cli(shared, "scan")[0], v.EXIT_DRIVER)

    def test_ecc_hint(self):
        driver = FakeDriver([FakeMemory(40)], [gpu_info(ecc=True)])
        self.assertIn("row remapping", self.run_cli(driver, "scan", *SMALL)[1])

    def test_missing_driver(self):
        with mock.patch.object(v, "load_library", return_value=None), self.assertRaises(v.HoldError) as e:
            v.CudaDriver()
        self.assertEqual(e.exception.code, v.EXIT_DRIVER)


class HoldTest(Base):
    def test_other_programs_never_get_the_faulty_memory(self):
        memory, seen = FakeMemory(60, {20, 22}), {}

        def watch(*_):
            seen["free"] = {memory.alloc(MIB) - 1000 for _ in range(memory.mem_info()[0] // MIB)}
            seen["status"] = self.run_cli(driver, "status")
            raise KeyboardInterrupt

        driver = FakeDriver([memory])
        code, _, _ = self.run_cli(driver, "hold", *SMALL, watch=watch)
        self.assertEqual(code, v.OK)
        self.assertEqual(set(range(60)) - seen["free"], set(range(18, 25)))  # 20-22 plus 2 on each side
        self.assertEqual(seen["status"][0], v.OK)
        self.assertEqual(self.run_cli(driver, "status")[0], v.EXIT_UNPROTECTED)  # after it stopped

    def test_untested_tail_next_to_a_region_is_held_too(self):
        memory, free = FakeMemory(60, {55, 57}), []

        def watch(*_):
            free.append(memory.mem_info()[0] // MIB)
            raise KeyboardInterrupt

        with mock.patch.object(v, "TAIL_BLOCK", MIB):
            self.run_cli(FakeDriver([memory]), "hold", *SMALL, watch=watch)
        self.assertEqual(free, [53])  # 53-57 is the region, 58 and 59 were never tested

    def test_clean_card(self):
        driver = FakeDriver([FakeMemory(40)])
        self.assertEqual(self.run_cli(driver, "hold", *SMALL)[0], v.EXIT_CLEAN)
        self.assertEqual(self.run_cli(driver, "status")[0], v.EXIT_CLEAN)
        self.assertEqual(self.run_cli(driver, "run", "--", "x")[0], v.EXIT_CLEAN)

    def test_clean_result_expires_at_reboot(self):
        driver = FakeDriver([FakeMemory(40)])
        self.run_cli(driver, "hold", *SMALL)
        with mock.patch.object(v, "boot_id", return_value="another boot"):
            self.assertEqual(self.run_cli(driver, "status")[0], v.EXIT_UNPROTECTED)

    def test_too_much_bad_memory(self):
        code, _, err = self.run_cli(FakeDriver([FakeMemory(40, range(40))]), "hold", *SMALL)
        self.assertEqual(code, v.EXIT_TOO_MUCH)
        self.assertIn("Nothing is held", err)

    def test_second_hold_is_refused(self):
        driver = FakeDriver([FakeMemory(60, {20})])
        codes = []

        def watch(*_):
            codes.append(self.run_cli(driver, "hold", *SMALL)[0])
            raise KeyboardInterrupt

        self.run_cli(driver, "hold", *SMALL, watch=watch)
        self.assertEqual(codes, [v.EXIT_ALREADY])

    def test_scan_next_to_a_hold(self):
        memory, codes = FakeMemory(60, {20}), []
        driver = FakeDriver([memory])

        def watch(*_):
            codes.append(self.run_cli(driver, "scan", *SMALL, pids=[os.getpid()])[0])
            raise KeyboardInterrupt

        self.run_cli(driver, "hold", *SMALL, watch=watch)
        self.assertEqual(codes, [v.OK])  # the holder does not count as a busy GPU, and the rest is clean

    def test_dead_holder_is_noticed(self):
        code = ("import os,sys; sys.path.insert(0, %r); import vramhold as v; s = v.State('GPU-0'); s.acquire();"
                "s.write(state='active', held_mib=8, rechecks=0); print(v.read_state('GPU-0') is not None,"
                "flush=True); os._exit(1)" % os.path.dirname(v.__file__))
        done = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(done.stdout.strip(), "True")
        self.assertTrue(os.path.exists(os.path.join(self.dir, "GPU-0.json")))
        self.assertIsNone(v.read_state("GPU-0"))

    def test_recheck_reports_faults_in_held_memory(self):
        memory = FakeMemory(4, {1})
        held = [memory.alloc(MIB) for _ in range(3)]
        args = v.build_parser().parse_args(["hold", "--recheck", "0.0001", *SMALL])
        state, lines = mock.Mock(), []
        state.write.side_effect = [None, KeyboardInterrupt]
        with mock.patch.object(v.Scanner, "_stress"), mock.patch.object(v.time, "sleep"), \
                self.assertRaises(KeyboardInterrupt):
            v.watch(memory, held, args, mock.Mock(), state, {}, 1, lines.append)
        self.assertIn("4 errors", lines[0])
        self.assertIsNotNone(state.write.call_args[1]["last_reproduced"])

    def test_one_unprotected_gpu_makes_status_fail(self):
        driver = FakeDriver([FakeMemory(40), FakeMemory(40)])
        self.run_cli(driver, "hold", "--gpu", "0", *SMALL)
        self.assertEqual(self.run_cli(driver, "status", "--gpu", "0")[0], v.EXIT_CLEAN)
        self.assertEqual(self.run_cli(driver, "status")[0], v.EXIT_UNPROTECTED)


class RunTest(Base):
    def test_refuses_without_protection(self):
        with mock.patch.object(v.os, "execvp") as start, mock.patch.object(v.subprocess, "call") as call:
            code, out, _ = self.run_cli(FakeDriver([FakeMemory(9)]), "run", "--", "train")
        self.assertEqual(code, v.EXIT_UNPROTECTED)
        self.assertFalse(start.called or call.called)
        self.assertIn("not started", out)

    def test_starts_the_command(self):
        with mock.patch.object(v, "protection", return_value=(v.OK, [], [])), \
                mock.patch.object(v.os, "execvp") as start, mock.patch.object(v.subprocess, "call") as call:
            self.run_cli(FakeDriver([FakeMemory(9)]), "run", "--", "train", "--gpu", "3")
        used = call.call_args[0][0] if v.WINDOWS else start.call_args[0][1]
        self.assertEqual(used, ["train", "--gpu", "3"])


class StressTest(unittest.TestCase):
    def test_traffic_reaches_all_blocks_and_keeps_the_data(self):
        for count in (2, 7, 8, 19, 24):
            memory = FakeMemory(count)
            scanner = v.Scanner(memory, [memory.alloc(MIB) for _ in range(count)], MIB, 1)
            self.assertEqual(scanner.sweep("random", 0.01), [], count)
            self.assertGreaterEqual(len(memory.copied), count - 1)


class PlanTest(unittest.TestCase):
    def test_region_is_solid_and_lone_blocks_stay_small(self):
        self.assertEqual(v.plan_hold([10, 14, 40], 100, gap=5, margin=3), list(range(7, 18)) + [39, 40, 41])

    def test_margin_is_clipped(self):
        self.assertEqual(v.plan_hold([0, 1, 9], 10, gap=1, margin=2), [0, 1, 2, 3, 8, 9])

    def test_nothing_bad(self):
        self.assertEqual(v.plan_hold([], 10, 5, 3), [])

    def test_pattern_offsets_stay_inside(self):
        for i in range(5000):
            self.assertTrue(0 <= v.pattern_offset(i, 8 * MIB) < 8 * MIB)

    def test_inverted_pattern_covers_both_values_of_every_bit(self):
        a, b = v.pattern("random", 1, 8192), v.pattern("inverted", 1, 8192)
        self.assertTrue(all(x ^ y == 255 for x, y in zip(a, b)))

    def test_differences_are_limited(self):
        self.assertEqual(len(v.differences(b"\xff" * 8192, bytes(8192), limit=5)), 5)


class InstallTest(Base):
    def dry_run(self, *argv):
        return self.run_cli(None, "install", "--dry-run", *argv)[1]

    def test_held_memory_is_left_alone_by_default(self):
        self.assertEqual(v.build_parser().parse_args(["hold"]).recheck, 0)

    def test_unit_keeps_the_options(self):
        text = self.dry_run("--mode", "deep", "--gpu", "1", "--before-docker")
        self.assertIn("hold --gpu 1 --mode deep", text)
        self.assertIn("docker.service", text)
        self.assertIn("Restart=no", text)

    def test_unit_options_parse_again(self):
        line = next(x for x in self.dry_run("--user", "--dwell", "2").splitlines() if x.startswith("ExecStart="))
        args = v.build_parser().parse_args(line.split("vramhold.py ")[1].split())
        self.assertEqual((args.dwell, args.mode, args.max_hold), (2.0, "normal", 15.0))


if __name__ == "__main__":
    unittest.main()
