# Contributing

Everyone is welcome to contribute. You do not need to ask first, and you do not need to write code.

## Report a card

This helps the most. Only one faulty card has been tested so far. Open an issue with the
[Report a card](https://github.com/ducln-me/vramhold/issues/new?template=card-report.yml) form, above all if
vramhold did *not* help.

## Change the code or the documentation

1. Fork the repository and create a branch.
2. Make your change. Add a test if the behaviour changes.
3. Run the tests. They use a fake GPU, so you need no NVIDIA card:
   ```sh
   python3 -m unittest discover -s tests
   uvx ruff check .      # optional style check
   ```
4. Open a pull request. The tests then run on Linux and Windows.

Small fixes can go straight to a pull request. For a larger change, open an issue first so that nobody does the
work twice.

Please keep to these rules:

- `vramhold.py` stays one file, standard library only, Python 3.9 or newer.
- Say what you tested on a real GPU and what you did not. "Not tested on a GPU" is fine, as long as it is said.
- Be careful with anything that accesses held memory. On our card that traffic corrupted memory outside it.
- Do not post GPU UUIDs, serial numbers or private paths. `scan --json` hides the UUID by default.

## Where help is needed

- `hold` on Windows and WSL2 with a real GPU. Does the driver move held memory?
- Machines with several GPUs, and the Kubernetes example.
- `install` across a reboot on different distributions.
- Creating full compute load during the scan without the CUDA toolkit. Some errors only appear under such load.
- More stable results: two scans of the same card can hold different amounts of memory.
- AMD and Intel GPUs. A backend needs the methods of `CudaMemory` and a list of GPUs like the one from
  `CudaDriver`. Please test it on real hardware.

## License

Contributions are published under the [MIT license](LICENSE) of this project.
