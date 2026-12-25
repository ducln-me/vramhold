# Contributing

The most useful contribution is a **card report**: open an issue with the "Report a card" form, also when
vramhold did *not* help. Only a few faulty cards have been tested.

For code:

- Run `python3 -m unittest discover -s tests`. The tests use a fake GPU.
- Keep `vramhold.py` one file, standard library only, Python 3.9 or newer.
- Say in the pull request what you tested on a real GPU and what you did not.
- For another GPU vendor, provide a class with the methods of `CudaMemory` and one that lists GPUs like
  `CudaDriver`. Please include a test on real hardware.
