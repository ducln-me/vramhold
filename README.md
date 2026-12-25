# vramhold

Keep programs away from faulty video memory on NVIDIA GPUs.

> **Experimental.** On the one faulty card we tested, `vramhold` removed most memory errors, **not all of them**.
> Use it to make a failing card more usable, not to make it trustworthy.

GeForce cards have no ECC and cannot retire bad memory pages. When part of the memory fails, any program that
lands on it gets silently wrong data: failed training runs, changed model outputs, crashes. `vramhold` finds the
failing regions and keeps them allocated, so the driver cannot give them to anything else. PyTorch, containers,
games and the rest need no changes.

It does not repair the card. If you have a warranty, use it first.

For PyTorch models, [vramecc](https://github.com/ducln-me/vramecc) also checks and repairs the weights, for the
errors that get through.

## Quick start

You need Linux, Python 3.9+ and the NVIDIA driver. No CUDA toolkit, no Python packages, no root.

```sh
curl -LO https://raw.githubusercontent.com/ducln-me/vramhold/main/vramhold.py

python3 vramhold.py          # one-minute check
python3 vramhold.py hold     # find the bad regions and hold them until you stop it
```

Or install it as a command: `pipx install git+https://github.com/ducln-me/vramhold`

Stop other GPU programs first: memory they use can be neither tested nor held.

| Command | What it does |
|---|---|
| `vramhold scan` | Test and report only. `--mode quick`, `normal` or `deep` |
| `vramhold hold` | Test, then hold the bad regions while it runs |
| `vramhold status` | Is this GPU protected right now? |
| `vramhold run -- CMD` | Start `CMD` only if the GPU is protected |
| `sudo vramhold install` | Do this at every boot (systemd). `--user` works without root |
| `sudo vramhold uninstall` | Remove the service |

With several GPUs, all are handled by default. Choose one with `--gpu 0` or its UUID.

For Docker see [examples/compose.yaml](examples/compose.yaml). One container protects the whole machine. With
`install`, add `--before-docker` so that containers cannot start before the scan is done.

## Results

One faulty RTX 3090 (24 GB, driver 550, Linux), December 2026.

| Test | Nothing held | 3.65 GiB held |
|---|---|---|
| `vramhold` stress scan | 100 to 121 errors in each random-data sweep | 0 errors in 8 sweeps (4 with random data) |
| Separate PyTorch test under full compute load | 811 errors in 90 passes | 2 errors in 12 passes |

The second row is not a like-for-like comparison: with memory held, the test had fewer and shorter passes (10
instead of 25 seconds of load) and covered less memory. The two remaining errors were far apart, outside any region
we could identify.

Other things we saw on this card:

- Errors appeared only while memory was busy. Data that was written and left alone had no errors.
- Scans differ: two `normal` scans on the same day held 3.65 and 2.89 GiB, and `quick` scans held 1.7 to 2.3 GiB. A
  longer scan protects better.
- Heavy traffic inside the held memory caused 190 errors in a region outside it.
- Lowering the memory clock from 9501 to 5001 MHz did not help: 197 errors instead of 160 in the same test.

## What works where

| System | State |
|---|---|
| Linux, GeForce without ECC | Tested on one faulty RTX 3090, driver 550. `install` was not yet tested across a reboot |
| Docker | `hold` and `status` tested on the same card. The compose file itself was only checked for syntax |
| Several GPUs | Only tested with a simulated GPU |
| Windows, WSL2 | Never run on a real GPU. Treat `hold` as an experiment: Windows may move video memory |
| Kubernetes | [Example](examples/kubernetes.yaml), never run |
| Cards with ECC | Use NVIDIA's own page retirement or row remapping instead |
| AMD, Intel | Not supported |

Have a faulty card? A [card report](https://github.com/ducln-me/vramhold/issues/new?template=card-report.yml)
helps, above all if vramhold did not help.

## How it works

1. Fill nearly all free video memory with known data, in 8 MiB blocks.
2. Copy data heavily in one place after another, across the whole memory. On our card, weak cells only failed
   while memory in the same region was busy. A test that writes, waits and reads found nothing.
3. Read everything back and compare it on the CPU. Repeat with random, inverted, all-zero and all-one data.
4. Join bad blocks that are close together and add a margin, because one scan never finds every weak cell.
5. Release everything else.

Locations are searched again at every start, as addresses change. The held memory is then left alone:
on our card, testing it again caused errors in memory outside it.

## Limits

- **It may not catch everything.** See the results above.
- **No errors seen does not mean healthy.** Faults can be rare or need heat. Check again from time to time, and
  do not rely on a failing card where a wrong result matters.
- **The driver could move held memory.** We have not seen it on Linux, but NVIDIA does not promise it. The author
  of [vram-guard](https://github.com/Holozing1/vram-guard) saw it happen on Windows after sleep and resume: the held
  memory was still allocated but no longer covered the fault. Sleep and resume are untested here; restart `vramhold`
  after them.
- **Memory in use during the scan is not covered**, including the driver's own.
- **When vramhold stops, the memory is released.** It does not restart by itself: free the GPU, then start it.
- It holds nothing if more than 15% of the memory looks bad (`--max-hold`).

## Exit codes

| Code | Meaning |
|---|---|
| 0 | `scan`: no error seen. `status`, `run`: protected. `hold`: stopped on request |
| 10 | No fault seen, so nothing is held |
| 11 | GPU in use, or too little memory could be tested |
| 12 | Too much bad memory, nothing is held |
| 13 | Driver or GPU problem |
| 14 | Not protected |
| 15 | Already held by another vramhold |
| 20 | `scan`: errors found |

## Related projects

The idea is not new. `vramhold` started from [vramguard](https://github.com/PSthelyBlog/vramguard), which also has
a desktop panel icon. [vram-guard](https://github.com/Holozing1/vram-guard) does the same job for Windows and documents
pitfalls well. [gpu-vram-quarantine](https://github.com/JoshBolding/gpu-vram-quarantine) tests with CUDA
kernels and holds only the blocks that failed; it needs the CUDA toolkit.
[vram-lock](https://github.com/Keeo/vram-lock) is a small C++ tool with a Windows build. What `vramhold` adds is
traffic across the whole memory during the test, holding complete regions, and the `status`, `run` and `install`
commands. [memtest_vulkan](https://github.com/GpuZelenograd/memtest_vulkan) is a good independent check.

## Contributing

Everyone is welcome: card reports, bug reports, documentation and code. [CONTRIBUTING.md](CONTRIBUTING.md) explains
how to start and where help is needed.

## License

[MIT](LICENSE)
