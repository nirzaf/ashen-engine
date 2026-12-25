# Movie and image-sequence delivery on Linux

Use `agent render` for one JSON scene and `shot FILE.py render` for a trusted Python shot. The OpenGL and Warp launchers use the same writer. A dry run reports the resolved codec, wire format, quantizer or target rate, dimensions and color space under `plan.encoding` and its parent plan. The completed take adds the device and elapsed time in `receipt.json`.

```sh
./run.sh agent capabilities
./run.sh agent render daybreak --size 4k --fps 60 --codec h264 --crf 16 --dry-run
./run.sh agent render daybreak --size 4k --fps 60 --codec h264 --crf 16
./run.sh agent render glass --quality film --codec prores_hq
./run.sh agent render halo --quality cinema --codec hdr --fps 24
./run.sh agent render daybreak --quality film --codec png16
```

| `--codec` | Delivery | Color | Take contents |
| --- | --- | --- | --- |
| `h264` | High, 8-bit 4:2:0 | BT.709 SDR | `film.mp4` |
| `hevc` | Main 10, 10-bit 4:2:0 | BT.709 SDR | `film.mp4` |
| `hdr` | HEVC Main 10, 10-bit 4:2:0 | BT.2020 non-constant luminance, ST 2084 PQ | `film.mp4` |
| `prores` | ProRes 422, 10-bit 4:2:2 | BT.709 SDR | `film.mov` |
| `prores_hq` | ProRes 422 HQ, 10-bit 4:2:2 | BT.709 SDR | `film.mov` |
| `png16` | Lossless, 16 bits per RGB channel | Full-range SDR | `frames/00000000.png` onward |

The single-shot writer accepts 16-bit display RGB for SDR and floating-point linear Rec.709 for HDR. OpenGL and Warp produce those frames before handing them to the writer. The software writer uses `libx264`, `libx265`, `prores_ks` or `png`. It reads frames in presentation order and overlaps drawing with one background transfer at a time.

The original Bridge PNG workflow retains RGB8. Linux multi-shot films use RGB16 for SDR draws, fades and title compositing. Imported source movies retain the limits of their source precision. HDR films accept hard cuts between rendered scenes. Titles, fades and imported movie layers require SDR. PNG sequences are available for single-shot exports. Sequences have no embedded clock or audio. Use the frame rate from the receipt when importing a sequence.

## Quality and acceleration

- For H.264 and HEVC choose `--crf 1` through `--crf 51` or `--bitrate` in bits per second. Lower CRF values generally increase quality and file size. The default is 16. A target rate such as `--bitrate 16000000` sets a variable bitrate with headroom for complexity.
- `--encoder software` is the default on every GPU. `--encoder nvenc` requests hardware encoding for H.264 or HEVC. In that mode the CRF number selects the NVENC constant-quality target. These numbers are encoder-specific. The `nvenc` capability map lists formats that passed a small encode probe. The driver still has to support the selected dimensions and frame rate. An unavailable explicit encoder produces an error.
- Select a different FFmpeg binary through `ASHEN_FFMPEG`. A CUDA device can render without an NVENC unit. Likewise an OpenGL scene can use NVENC if the separate hardware encoder is available.
- MCP and JSON use the same `encoder`, `codec`, `crf` and `bitrate` fields. Use `--dry-run` or `dry_run: true` to check the result before committing to a long draw.

## Color pipeline

The SDR pass preserves the renderer's display-referred look. The writer feeds full-range RGB to FFmpeg and sets the matrix, primaries and transfer on the frame and output. Movie YUV is video range. Chroma downsampling affects thin colored detail, even at high bitrates. Use `png16` to check exact pixel values independently of a player or decoder.

For HDR the renderer bypasses SDR highlight compression. The writer transforms linear-light primaries into BT.2020, scales diffuse white to 203 cd/m², and compresses peaks above 400 cd/m² toward 1,000 cd/m² while preserving RGB ratios. ST 2084 is applied before YUV conversion. This follows the [Metal packing function](../mac/metal/Core.metal). The writer records colorimetry and transfer tags. It does not create calibrated mastering-display metadata or dynamic HDR metadata. Check the result on a calibrated PQ display before delivery.

## Resume a local scene

```sh
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec h264 --resume
```

Enable `--resume` on the first attempt and repeat the same command after an interruption. It is a local JSON scene option. Each new take gets its own movie. Valid frames in `.build/checkpoints/` are reused and encoded in order from the start. The key includes the scene, resolved plan, shader digest, size, count, playback rate and codec. Keep external assets and engine code unchanged between attempts. The key does not cover every external dependency.

Each saved NPY array has a 32-byte checksum after its pixels. The checksum covers the render key, frame number, pixel type and pixel data. A damaged frame, a frame copied from another timestamp or render, or an older checkpoint without a checksum is redrawn. Finish existing resumable jobs with their original engine build to reuse older checkpoints. Checking the pixels adds one pass over each saved frame in memory.

Each RGB16 or FP16 frame costs roughly 6 bytes per pixel before filesystem overhead. One second at 3840 × 2160 and 60 fps uses about 2.78 GiB for checkpoint pixels. FP32 frames use twice as much. The receipt reports `resumed_frames`. A successful encode clears the matching numbered checkpoints. Incomplete files are redrawn. The normal writer skips this disk cache.

## Reproduce the codec measurements

```sh
./run.sh script tools/benchmark_export.py
./run.sh test
```

The [ramp benchmark](../tools/benchmark_export.py) feeds three identical 640 × 64 frames at 60 fps to each available software codec. It reads decoded luma directly from each video and compares it with the intended normalized ramp. For PQ the reference is a separately computed ST 2084 ramp from black to 203 cd/m². For PNG it compares all three original RGB channels. The code count uses the center row of the first frame. The adjacent-equal percentage covers all horizontal pairs in all three frames. PSNR uses a unit peak. These measurements isolate coding precision and compression. A neutral ramp cannot predict the size of a complex movie.

### Measured on Linux x86-64 with FFmpeg 7.0.2

The 10-bit movie paths select `zscale` with ordered dither when available. Otherwise they use `swscale`. The receipt records the selection in `plan.encoding.conversion`. Here the 16-bit RGB ramp's white endpoint reached video code 940 through `zscale` and 943 through `swscale`, measured before compression. The comparison below uses decoded video and includes compression error. H.264 retains its original scaler.

| Format | Bytes | Distinct codes | Equal neighbors | PSNR, dB | Fallback PSNR, dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| H.264 High | 1,721 | 221 | 65.571% | 51.194 | — |
| HEVC Main 10 SDR | 3,402 | 616 | 3.756% | 63.162 | 52.764 |
| HEVC Main 10 PQ | 3,392 | 253 | 60.524% | 63.699 | 53.868 |
| ProRes 422 | 8,471 | 639 | 0.411% | 68.772 | 52.776 |
| ProRes 422 HQ | 11,507 | 616 | 3.678% | 67.560 | 52.805 |
| RGB PNG16 | 14,421 | 640 | 0% | Lossless | — |

A bright PQ ramp occupies fewer codes near diffuse white than an SDR ramp. A count of distinct values alone cannot determine precision. On this signal both ProRes encoders reduced error with `zscale` despite a slight increase in repeated adjacent codes. The [codec tests](../linux/tests/test_encode.py) also round-tripped every one of the 65,536 possible 16-bit channel values through PNG, checked a saturated linear red against expected PQ luma and chroma, and checked the tagged transfer, primaries and matrix.

All eight export tests passed with FFmpeg 7.0.2 and 8.1.2 on this machine. The synchronization test multiplexed one second of digital silence using the existing 48 kHz stereo AAC path. It checked all 120 decoded video timestamps and audio packet bounds from sample 0 through the end at 48,000. It did not test audible cue placement. The restart test interrupted a six-frame render, then supplied an empty file, a truncated pixel array and a stale RGB8 array. The writer reused one complete RGB16 frame and redrew the remaining five.

The installed configuration offered no working NVENC encoder. Hardware encode quality, HDR display calibration and compression behavior on longer scenes remain unverified in this codec-only benchmark.

## Daybreak cut and timing

A local Film take used NVIDIA GeForce MX330 EGL with four MSAA samples, four shutter samples, a 180° shutter and 3072 px shadow cascades. Both internal and delivery size were 3840 × 2160. The silent H.264 High movie used software libx264 at CRF 16, limited-range YUV 4:2:0, BT.709 primaries, matrix and transfer. It occupied 2,663,468 bytes.

[The verifier](../tools/verify_daybreak.py) decoded 60 frames, checked every presentation timestamp from 0 through 59/60 s and found a duration of exactly one second. In the reduced RGB comparison the change from frame 29 to 30 was 97.79 levels out of 255. The largest change elsewhere was smaller by a factor of 51.76. Relative to the difference between frames 28 and 31, the normalized projections of the two boundary residuals were 0.00111 and 0.00010. These values are sensitive to motion as well as blending. The four-frame sheet showed the ring through frame 29 and the sky and thin mast from frame 30. Full-size RGB PSNR relative to the original RGB16 buffers was 40.70 dB at frame 29 and 45.72 dB at frame 30.

This take was rendered during development, with the earlier floating-point readback and RGB16 conversion on the host. The later GL path packs to unsigned 16-bit channels on the device. The resumed invocation reused six complete frames. Its receipt reports 1,735.355 s including thermal pauses and encoding, excluding the earlier attempt. Peak process RSS from GNU time was 2,144,192 KiB. The renderer occupied 1,384 MiB of graphics memory in an observed NVIDIA sample. Neither number gives total system memory. Use the [matched fixture measurements](render-benchmarks.md) for per-frame performance.

An independent [software GL run](https://github.com/nirzaf/ashen-engine/actions/runs/51661917331/job/159693005081) on llvmpipe with LLVM 20.1.2 used the newer RGB16 output pass. It took 766.099 s end to end for 60 frames at 3840 × 2160. The 2,644,896-byte H.264 High movie passed the same decode checks. The cut ratio was 51.66 and the two residual projections were 0.00116 and 0.00015. This runner also produced 24-frame, 160 × 90 Film exports in both PNG16 and HEVC PQ. The software runner and the paused laptop job had different operating conditions. Their elapsed times do not establish relative GPU and CPU speed.
