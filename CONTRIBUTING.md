# Contributing

Start from `main` in a full checkout. Pick one change and the [shot that shows it](QUALITY.md). Keep `Ashen Core/` and `Ashen Bridge/` intact. Their release checks depend on the original files. For changes to the original Core see the [upstream guide](https://github.com/nkieswetter/ashen-engine/blob/main/CONTRIBUTING.md).

## Where to work

- Shared scene, agent and film code lives in `mac/studio/`. Metal lives in `mac/metal/`, the viewer in `mac/app/`, OpenGL in `linux/` and CUDA in `gpu/`. [Connect](CONNECT.md) uses `mac/studio/connect.py` and `connect/`.
- For parallel work, write a module function for one item. Use its own seed and avoid shared writes. Pass the function and items to [crew](mac/studio/crew.py) with `each` for ordered results or `every` for reuse. Never start processes or threads for speed or choose a core count. See [the Linux check](https://github.com/embwl0x/ashen-engine/blob/main/linux/tests/test_one_core.py).
- Keep editable examples in `examples/` and local renders in `takes/`. The repository and the two engine packages have [different front pages](https://github.com/embwl0x/ashen-engine/tree/main/docs/engine).

## What to show in a pull request

Explain what changed, what you verified and what remains unchecked. For rendering changes, compare the same frame before and after. Give the scene, command, OS, device, driver or Metal version, Python and package versions. Say whether Standard changed. For motion, check the movie as well as the board.

Run `./run.sh agent capabilities` on the target and `./run.sh test` on Linux. On Mac, `.venv-metal/bin/python -I -B mac/tests/test_lamps.py` checks lamps on sculptures. [CI](https://github.com/embwl0x/ashen-engine/blob/main/.github/workflows/checks.yml) covers macOS 15 and Ubuntu x86_64 and ARM64. It checks Warp on CPU. Keep release checks. Record results and limits in [QUALITY.md](QUALITY.md).

## Licences and credits

New contributions come in under the [Apache License 2.0](LICENSE) and stay credited to you.

Keep the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) with the files. Identify the source and permissions for anything you bring in, credit its authors and mark files you modified. Leave out local environments, private logs and credentials. Report security concerns privately to the repository owner.
