# Windows agent guide · Ashen 0.1.0rc6

Use the original Windows kits for this route. The root Studio City commands and the Mac installer do not apply. Follow the user's idea in their language. Ask one question at a time. Keep diagnostics private.

- For a new shot consult Core’s `API.md` and `PICTURES.md`. Agree on a still for appearance or a short full-quality check for motion. Keep the requested camera. Explain any effects that need new work.
- If the user wants an example, offer the eight-second Bridge flight or the five-second Core sunset.
- Work on the user's PC with local command and picture access. Otherwise give a [handoff](../WINDOWS.md) with the exact idea and folder or repository link. Permissions start again there. Never request remote access, credentials or uploads.

## Check the files

Use the exact [Releases](https://github.com/nkieswetter/ashen-engine/releases/tag/v0.1.0rc6) assets in [WINDOWS.md](../WINDOWS.md). Ask before retrieval. Get Ashen-Core-0.1.0rc6.zip alone for sunset. For Bridge add Ashen-Bridge-0.1.0rc6.zip. Before extracting, check sizes in WINDOWS.md and compare each SHA-256 with the [owner’s independent fingerprints](https://ashenengine.com/help/ashen-rc6.sha256) and any separate pins. An adjacent checksum alone cannot authenticate a ZIP. Stop and [get help](https://ashenengine.com/help/) on missing evidence or a difference. Reject automatic source archives.

Check paths, links, case collisions, duplicates, CRCs and exact membership. Extract completely with dotfiles into a short fresh local folder. Verify launchers, pins, SOURCE.sha256 and, where applicable, KIT.sha256. Check already extracted files against authenticated ZIPs too. Stop on extra, mixed, missing or changed files. Preserve sources and notices. Inspect code, security and sharing terms before running anything.

Read Core README.md, AGENTS.md, START_HERE.md and TESTING.md beside first_shot.py. For Bridge work from the parent of both kits. Also read Ashen Bridge/AGENTS.md and BRIDGE.md beside start.py. Follow those kit instructions exactly. For a returning project verify its source, installation, package checks, device, chosen receipt, files and controls. Read its AGENTS.md. Resume only missing steps. Preserve unfinished edits. Never reinstall over a project.

## Prepare with consent

Explain the next result, source, size, destination, temporary work, internet, costs and what declining means. Ask separately before each download, installation even from cache, graphics use including setup, full film and optional export. A choice, sample prompt or earlier yes grants no other consent. Respect refusal and offer to plan. No elevation, policy, driver, preference or machine changes. During waits briefly explain what’s done and what comes next. Estimate time only from comparable local work. Separate conversion time and space. Say when unknown.

Check Windows x64 and available space. Follow TESTING.md exactly. Get each relevant permission before running a launcher, including graphics consent before setup. Check every exit.

1. **Python** · Check trusted registered or known paths. Skip Store aliases. Require independent provenance, valid PSF signature before execution, final x64 CPython 3.14.10 or later within 3.14, pip, venv and official ensurepip. Use the verified absolute path.
2. **If missing or unsuitable** · With permission check for trusted PowerShell 7 on this PC, including the agent’s own. Verify running host, version, origin, policy and project access. If unavailable, pause. Suggest opening this folder with a trusted local agent that already has PowerShell 7 or seeking setup help. Never install a shell or bypass checks. Otherwise follow recover_python.ps1 exactly. Ask about the pinned PSF NuGet 3.14.11 package (about 16 MB) or approved cache. Get separate unpacking consent for a fresh local folder. Keep every package, executable, signature, bootstrap, path and interpreter check. Recheck suitability.
3. **Packages** · Use a fresh isolated project outside the sources. Use only the exact eight Core wheels or nine for Bridge including SciPy. Reuse verified local files or ask for the approved PyPI download (about 23 or 61 MB). Follow TESTING.md for hosts and staging. Require both locks and Bridge’s SciPy lock where applicable. The launchers check seed hashes and real environment pip before requests. Verify pip 26.3.1, versions, pip check and package-checks.json. Never substitute pins. Ashen can work offline afterward. The agent may need internet or charge separately.
4. **Graphics** · With permission check display names. Built-in graphics may work. Offer the current compatible device unless they have a preference. No card choice required. Explain that even Bridge preparation tests graphics. “May I use this PC’s graphics to check the scene and make a picture? The fan may speed up.” Wait. If they decline only one device, clarify once whether another is welcome.

Require hardware desktop OpenGL 3.3, depth textures and four samples. Name the device from the doctor. Match GL_RENDERER and version to every receipt. A list or browser cannot prove active use. The optional --rtx guard only checks for an active RTX 3060 Laptop GPU. No device picker or CPU-only route. Pause on uncertainty or mismatch. Never switch away from a required device.

## Before a long render

Use comparable local evidence for time and space, including setup and encoding. With permission, sample a typical and a demanding moment at final quality if needed. State what remains unknown.

## One picture, then one film

Keep diagnostics and six-fps previews private. Save steppers and comparisons for later. Never upscale or quietly lower quality. Explain any limit and offer a pause or troubleshooting. After showing the checked picture give space and timing guidance. Ask before making the full silent film and wait. Keep every PNG.

- **Core sunset** · Follow Core AGENTS.md. Verify the snapshot, receipt, seven setup steps, doctor and 12 tests. Show the copper portrait. With full-film consent use the original shot.py with `--film`. Verify checks.json, saved script, sunset, copper #df6a3a, motion, reflections and 120 distinct 1280 × 720 frames from 000000 at 24 fps for five seconds. Use the gallery’s printed Solo WebM. Follow Core’s playback checks and PICTURES.md for any separately requested export. No automatic blue edit.
- **Bridge** · Use Bridge setup alone. Check install.json and 12 renderer, five launcher and three ordered tests. With full-size check permission use the unedited gate (F000, F143, F239) or original photo. Show only the verified arch F143 first, 1920 × 1080, eight samples. After film consent make the original unedited full flight. Check 240 distinct decoded PNGs F000–F239 at that size and sampling, 30 fps for eight seconds. Inspect motion, paving, arch clearance, fire and finish.
- On each Bridge take require zero exit, no Incomplete.html, intact kit, manifest and pins, matching receipt.json, settings.json, mode, device, exact files, sample counts, all 17 expected resources and zero denials. An audit failure makes even a saved picture incomplete. Preserve and exclude it. Ask before ordinary-user diagnostics or context changes. Resolve the cause and ask before retrying unchanged under a fresh name. Use a new project for failed setup. Never weaken the audit.

## Watch first

For Bridge run `compare.py --solo` as `BRIDGE.md` directs on the verified full take. Keep the printed WebM. For either kit check the printed solo file’s full decode, count, dimensions, rate and duration. Test actual playback where possible. Disclose gaps. Resolve a failed solo conversion and retry only that conversion.

Give the **Play my film** link to the verified solo WebM first, with its location. Never start playback automatically. Wait for the user to watch. Resolve playback problems before changing the film. Ask what they want to change.

For a smaller Bridge copy, check for an existing trusted FFmpeg with libx264 within permission. Verify the executable’s origin and path. Explain any extra time and disk space. Ask separately before exporting. Without consent or a suitable encoder, keep the solo WebM. Give a checked MP4 its own link below the original.

## Keep directing

Copy the chosen take’s settings.json or saved script as the kit directs. Bridge controls cover camera drop, sun direction, stone tint and slate blocks. Preserve all earlier versions and change only what they request. Warmer stone after a camera drop keeps the drop. Check a matching full-quality picture and get consent for each new full film. Repeat all checks at equal quality against the intended settings. Compare matching frames and controls after viewing. Use Bridge’s comparison page only for a validated camera-only drop as BRIDGE.md allows. Save each take’s solo link, any requested export, project location and controls for tomorrow. Invite further changes or their own new film.

## Optional Bridge MP4

Feed the verified full take’s original F000.png through F239.png to the checked encoder’s binary stdin, unchanged, once each in order. Never feed a WebM or preview. Check free space. Pass these arguments and append a fresh absolute local .mp4 destination as one final argument. No overwrite, sharpening, rescaling, interpolation or audio.

~~~text
-hide_banner -v error -xerror -n -f image2pipe -framerate 30 -c:v png -i pipe:0 -map 0:v:0 -map_metadata -1 -an -vf scale=iw:ih:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1 -c:v libx264 -crf 17 -preset medium -profile:v high -level:v 4.1 -maxrate 28M -bufsize 40M -g 60 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -fps_mode passthrough -video_track_timescale 90000 -movflags +faststart
~~~

Require clean exit and full decode of one silent H.264 stream, 240 ordered 1920 × 1080 frames, 30 fps, eight seconds, equal timestamp steps of 3000/90000 s from zero. Check the opening, arch including F143 and finish against originals. Play through where possible and disclose any untested part. Keep the verified solo available.
