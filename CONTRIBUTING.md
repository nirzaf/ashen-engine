# Contributing

This fork keeps the original Ashen Core and Ashen Bridge release trees unchanged and adds the Mac (`mac/`), Linux (`linux/`) and CUDA (`gpu/`) renderers around them. The steps below follow the [original project's contribution guide](https://github.com/nkieswetter/ashen-engine/blob/main/CONTRIBUTING.md), adapted to this layout.

## Propose a change

1. Fork the repository, branch from `main` and make one focused change.
2. Leave `Ashen Core/` and `Ashen Bridge/` as released. Their launchers check every source file against `SOURCE.sha256` and `KIT.sha256`, so an edited release tree fails by design. Put new behaviour in `mac/`, `linux/`, `gpu/` or `examples/`. Changes to the original Core itself belong in the [original repository](https://github.com/nkieswetter/ashen-engine), which asks contributors to email support@ashenengine.com before code changes.
3. Open a pull request. Say what changed, how you tested it and what you couldn't test.

## Testing

- Linux: `./run.sh test`, plus a render of the scenes your change touches. CI runs the same checks on Intel and ARM.
- Mac: `./run.sh agent capabilities` and a preview of the affected scene.
- For rendering changes, include matching before and after frames, and list the operating system, graphics device, OpenGL or Metal version, Python and dependency versions. Say whether frames rendered at standard quality are unchanged.
- Keep the release checks intact and describe your own tests separately.

## Licences and credits

New contributions come in under the [Apache License 2.0](LICENSE) and stay credited to you.

Keep the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) with the files. Identify the source and permissions for anything you bring in, credit its authors and mark files you modified. Leave out local environments, private logs and credentials. Report security concerns privately to the repository owner rather than in an issue.
