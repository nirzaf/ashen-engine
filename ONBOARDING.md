# Set up Ashen on an Apple Silicon Mac

[Agent quick reference](AGENTS.md) · [Shot and MCP guide](STUDIO.md) · [Windows setup](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md) · [Windows assistant guide](https://github.com/embwl0x/ashen-engine/blob/main/docs/windows-onboarding.md)

Use the [Mac DMG](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sculpt/Ashen-Mac-Engine.dmg) for guided setup or the [Mac engine ZIP](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sculpt/Ashen-Mac-Engine.zip) for Studio, Core, MCP, Python shots and sound. Choose the full repository for the original Bridge demo, Windows kits or development on the latest branch.

**Returning to a working Mac?** Open the existing checkout. Run `./run.sh agent capabilities` there and continue with [the brief](AGENTS.md#turn-a-brief-into-a-film). If the user asked to verify setup, [check a preview](#3-build-locally-and-verify-metal) first.

## 1. Find the Mac and check the tools

Run these checks on the Mac that will render the film. A remote Linux workspace can prepare a scene, but it cannot run the Apple GPU backend. A chat agent needs local shell access for setup. An already connected MCP client can go straight to [the tool calls](STUDIO.md#connecting-an-mcp-client).

```sh
uname -sm
xcode-select -p
xcrun --find clang++
command -v git
command -v uv
```

Expect `Darwin arm64` and paths to the tools. If you see `Darwin x86_64`, check `sysctl -in sysctl.proc_translated`. A result of `1` means the process is running under Rosetta. Reopen a native terminal on that Mac. Intel Macs are unsupported. The renderer needs macOS 13 or later, which `sw_vers -productVersion` shows.

Install only missing prerequisites within the user's permissions. If the shell cannot find an existing uv installation, check `$HOME/.local/bin` and `/opt/homebrew/bin` first.

| Missing tool | How to proceed |
| --- | --- |
| Apple developer tools or Git | Run `xcode-select --install` and let the user complete the [Apple installer](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools). Check `xcrun --find clang++` again when it finishes. A working Xcode installation also qualifies. |
| uv | If Homebrew is available, run `brew install uv`. Otherwise follow the standalone steps below. |
| FFmpeg | Required for movies with audio, imported recordings or dialogue. Speech uses the installed macOS voice. Existing movies also need ffprobe. Check `sound` in `./run.sh agent capabilities`. Homebrew users can install both with `brew install ffmpeg`. Silent movies and music or effects WAVs work without it. |

If uv is missing and Homebrew is unavailable, use the [versioned standalone installer](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer). Download it into a fresh temporary folder and inspect it before execution.

```sh
uv_dir="$(mktemp -d)"
curl -fsSL https://astral.sh/uv/0.14.0/install.sh -o "$uv_dir/install.sh"
```

After reviewing the installer and confirming the installation is within the user's request, run

```sh
sh "$uv_dir/install.sh"
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

Keep the same shell for these commands or use the actual path printed by the installer.

## 2. Get the engine

Both Studio Director downloads contain the same engine, 12 scenes and agent guides. If you already extracted the ZIP, go to [step 3](#3-build-locally-and-verify-metal).

**Disk image.** Open `Ashen-Mac-Engine.dmg` in Finder and read `Start Here.html`. Open `Install Ashen.command` to install into `~/Applications/Ashen Studio Director`. The installer needs the tools in step 1 and internet access. It leaves existing folders untouched. The disk is read-only. Run your shots from the installed folder.

An agent can choose a fresh destination and receive the preview paths in Terminal. Adjust the volume name if Finder added a suffix.

```sh
"/Volumes/Ashen Studio Director/Install Ashen.command" --destination "$HOME/Applications/Ashen Studio Director"
```

After success, check the preview and receipt from the installer, eject the disk and use the installed launcher for `./run.sh agent capabilities`. Continue at [When setup is complete](#when-setup-is-complete). If setup stops after copying, resolve the missing prerequisite and resume from step 3 in that folder.

The disk image and installer are unsigned. If macOS blocks the installer, keep your security settings and copy the `ashen-engine` folder from the disk into a fresh, writable folder. Eject the disk and follow step 3 from that copy.

**Reuse an existing installation.** If the folder contains `run.sh`, `mac/studio/quality.py` and `examples/person.json`, continue to step 3. Keep existing takes and edits. A release ZIP has no Git history. For a Git checkout, check `git status -sb` and `git remote -v` before updating it.

**Upgrading from Studio 120 or earlier?** Check `./run.sh agent describe` for the installed examples. Studio Director includes `reverse`, `windwalk` and `dialogue`. If the installed release lacks a requested control, extract the current ZIP into a fresh folder alongside the earlier copy. Bring over the take’s `scene.json` or `shot.py` and any local assets. Point your MCP client at the new launcher. A saved revision ID belongs to the original installation.

**New Mac film or sound project.** Download and extract the [Mac engine ZIP](https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sculpt/Ashen-Mac-Engine.zip), or run these commands in a fresh writable project folder. Stop if a command fails.

```sh
curl -fL https://github.com/embwl0x/ashen-engine/releases/download/mac-studio-sculpt/Ashen-Mac-Engine.zip -o Ashen-Mac-Engine.zip
unzip -n Ashen-Mac-Engine.zip
cd ashen-engine
```

The archive includes the editable demos, agent guides, native source, launcher and dependency lock. Finished videos, audio previews and Bridge artwork are separate. If the executable bit is missing after extraction, use `chmod +x run.sh`.

**Original Bridge flight or full development checkout.** Use a separate folder with the complete kits. Skip this download for a Studio project, including Astra.

```sh
git clone https://github.com/embwl0x/ashen-engine.git
cd ashen-engine
```

A [full source ZIP](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip) also works. For Bridge, confirm that `Ashen Bridge/Bridge/pins.json` is present before rendering.

## 3. Build locally and verify Metal

From the checkout root, run each command in order. Stop on a nonzero exit and address the reported error.

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start
```

The initial setup needs internet access. The [launcher](run.sh) uses uv to provision ARM64 CPython 3.14.11 and install the [pinned packages](mac-arm64.lock). It builds the native library in `.build/`. Python and its environment live in `.python/` and `.venv-metal/`. Keep the checkout in place. Subsequent renders can run offline.

The capability report names the GPU in `device` and suggests render settings. The preview is the first actual draw. Its final JSON gives paths on the Mac.

- Open the PNG at `file`. For `start`, expect a gold sphere above water.
- Open the JSON at `receipt`. Check that `device.backend` is `Metal` and `device.name` matches the GPU in the capability report.

### When setup is complete

Give the user the checkout path from `pwd -P`, the GPU name and the preview. Mention any feature limits that affect their request. If they asked only for setup, ask “What would you like to see?” and wait for their idea. Keep the checkout for future shots. The launcher reuses the local environment and compiled library when their inputs are unchanged.

If the preview failed, report the failing step and use [troubleshooting](MAC.md#troubleshooting) before calling the Mac ready.

## 4. Make the requested film

When the user gives you an idea, choose a technique from the [feature index](FEATURES.md) and follow the [shot workflow](AGENTS.md#turn-a-brief-into-a-film). If they already gave you a brief during setup, continue with it immediately.

For a requested demo, the three-second [Halo](examples/halo.json) camera move uses the default raster renderer and produces a silent 1080p60 MP4.

```sh
./run.sh agent board halo
./run.sh agent render halo --dry-run
./run.sh agent render halo
```

Inspect the six frames before the movie. The plan should show 180 frames at 60 fps. The final JSON points to the movie and its receipt. Check both, open the result if possible and return the file or an accessible link. For an HDR version, repeat `--quality cinema` on the board, plan and render if supported.

| Next task | Guide |
| --- | --- |
| Add music, sound effects or recordings | [Sound guide](SOUND.md) |
| Create a scene from a brief | [Python shots](STUDIO.md#python-shots) |
| Direct a character | [Character guide](CHARACTERS.md) · [Terrain](MOVEMENT.md) · [Speech](PERFORMANCE.md) |
| Direct multiple angles and lens focus | [Two-angle workflow](DIRECTING.md) |
| Light glass, drop a key or create water | [Optics](OPTICS.md) · [Dynamics](DYNAMICS.md) |
| Render a 4K60 film | [4K60 workflow](STUDIO.md#a-4k60-shot) |
| Revise an object or animate the camera | [JSON scenes](STUDIO.md#data-edits-and-agent-tools) |
| Connect a local agent | [MCP setup](STUDIO.md#connecting-an-mcp-client) |
| Reproduce the original city flight | [Bridge commands](MAC.md#bridge) |
| Resolve a setup, quality or export error | [Troubleshooting](MAC.md#troubleshooting) |
