# Set up Ashen on an Apple Silicon Mac

**No terminal needed.** On macOS 13 or later [download the Mac app](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.dmg). Open the disk image. Drag Ashen into Applications and open it there. Choose **Set Up Ashen** for a new copy. If it finds yours, check the folder before choosing **Use It** or **Update and Use It**. The app includes Python, its packages and the renderer.

Give the folder shown in the app (usually `~/Ashen`) and [your film idea](https://github.com/embwl0x/ashen-engine#make-your-first-film) to an agent that can work there. The app can draw a first film of its own, [Halo](examples/halo.json) at 30 fps with sound. To verify the engine go to [step 3](#3-build-locally-and-verify-metal).

**Already set up?** Work in the existing folder with `run.sh`. Run `./run.sh agent capabilities`, then [make the requested film](AGENTS.md#first-picture). Use [Linux setup](https://github.com/embwl0x/ashen-engine/blob/main/LINUX.md) or the [Windows kits](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md) on other systems.

## 1. Find the Mac and check the tools

For a ZIP or source install, run on the Mac that will draw the film.

```sh
uname -sm
sw_vers -productVersion
xcrun --find clang++
command -v uv
```

Expect `Darwin arm64`, macOS 13 or newer and paths to both tools. For `Darwin x86_64`, run `sysctl -in sysctl.proc_translated`. If it prints 1, reopen a native terminal outside Rosetta. Intel Macs cannot run this build.

Install only missing tools within the user's permissions.

- For clang++, use Xcode or run `xcode-select --install` and let the user finish Apple's installer. Recheck clang++. Building the viewer from source also needs `xcrun --find swiftc` to succeed.
- For [uv](https://docs.astral.sh/uv/getting-started/installation/), check `~/.local/bin`, `~/.cargo/bin` and `/opt/homebrew/bin`. With Homebrew use `brew install uv`. Otherwise follow the linked installer instructions.

## 2. Get the engine

Already extracted? Start in the folder containing `run.sh` and skip to [step 3](#3-build-locally-and-verify-metal).

Download the [Mac engine ZIP](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.zip), or run these commands in a writable folder of your own. Stop if a command fails.

```sh
folder="$(mktemp -d ./Ashen.XXXXXXXX)" &&
curl -fL https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Mac-Engine.zip -o "$folder/engine.zip" &&
unzip -q "$folder/engine.zip" -d "$folder" &&
cd "$folder/ashen-engine"
```

If necessary restore execute permission with `chmod +x run.sh`.

For development or [the original Bridge flight](MAC.md#bridge), use the [full source](https://github.com/embwl0x/ashen-engine/archive/refs/heads/main.zip) instead, or run

```sh
git clone https://github.com/embwl0x/ashen-engine.git && cd ashen-engine
```

Check for `Ashen Bridge/Bridge/pins.json` before drawing Bridge.

## 3. Build locally and verify Metal

For a ZIP or source install, run `./run.sh setup` from the engine folder. Allow internet access and about 450 MB for first setup. It puts CPython 3.14.11 and [locked packages](mac-arm64.lock) in `.venv-metal/` and builds the renderer in `.build/`. After an interruption fix the reported error and repeat setup.

```sh
pwd -P
./run.sh agent capabilities
./run.sh agent preview start --size draft
```

Reuse a verified installer take if available. Otherwise open the preview's `file` and look for the gold sphere over water. In `receipt`, check `device.backend` is `Metal` and compare `device.name` with the reported GPU. A successful setup alone does not verify drawing. [Troubleshooting](MAC.md#troubleshooting)

### When setup is complete

Show the preview, folder, GPU and limits relevant to the request. If the user asked only for setup, ask “What would you like to see?” Otherwise [continue with the brief](AGENTS.md#first-picture).

## Stay up to date

Keep using the same folder. When the reply includes `update`, offer the release. Use **Update** in the app for both app and engine. Confirm the folder if the app asks. For an engine alone run `./run.sh update`. Keep a separate copy for work that must render as before. Redrawing an old scene uses the installed renderer.

- Packages keep takes and revisions. Local edits to unchanged files stay. Check the reported path under `kept/` for displaced edits and packages. After an interrupted exchange, run the launcher again.
- For Git, inspect `git status -sb` and `git remote -v` first. The updater needs a branch from this repository with no edits to tracked files. It only moves forward to the release. Preserve local work if it declines.
- A source ZIP has no Git checkout or package version. Download a fresh copy to update it.
- Restart any [MCP client](STUDIO.md#connecting-an-mcp-client). For a separate install, bring the take’s scene or script and its assets. Revision IDs belong to their installation.

The downloaded app checks for a new version when it opens and once a day. The command line can check once a day too. Turn that off with `./run.sh update off` and on with `./run.sh update on`. The app has **Check by Itself** and **Update Without Asking** in the Ashen menu.
