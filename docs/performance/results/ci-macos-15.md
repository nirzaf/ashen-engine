<!-- GitHub Actions run 52098089697 (job re-run), commit 2c2aa4a, job compare (macos-15). Copied from the job log. Peak RAM corrected: macOS reports ru_maxrss in bytes, so the log's figures were 1024 times too large. -->
### compilers-macos-15: arm64, arm, 3 CPUs

| Metric | gcc | clang | ftlc |
|---|---|---|---|
| Compiler | Apple clang version 17.0.0 (clang-1700.0.13.5) | Apple clang version 17.0.0 (clang-1700.0.13.5) | ftlc 0.4.26 (a64-macos, experimental) |
| Clean build, harness (s, median) | 7.361 | 6.288 | 0.141 |
| Clean build, shared library (s) | 5.795 | 5.267 | unsupported |
| Incremental build (s) | 1.380 | 1.220 | 0.138 |
| Shared library size | 146.4 KiB | 146.4 KiB | n/a |
| Harness size (stripped) | 151.1 KiB | 151.1 KiB | 260.0 KiB |
| Start-up (ms) | 48.0 | 32.8 | 43.2 |
| Peak RAM (MiB) | 35.3 | 38.2 | 29.1 |
| cloth (ms, median / p95) | 64.2 / 80.5 | 68.2 / 78.0 | 85.3 / 97.8 |
| bend (ms, median / p95) | 7.0 / 7.9 | 6.6 / 7.7 | 13.6 / 15.6 |
| picture_fill (ms, median / p95) | 48.3 / 57.6 | 38.0 / 40.5 | 52.4 / 58.0 |
| picture_sharpen (ms, median / p95) | 23.7 / 31.1 | 24.2 / 40.1 | 42.4 / 47.1 |
| clay_mesh (ms, median / p95) | 22.1 / 25.3 | 26.7 / 30.3 | 29.2 / 35.6 |
| clay_field (ms, median / p95) | 19.9 / 22.0 | 19.7 / 21.6 | 26.8 / 30.4 |
| Outputs equal to reference | yes | yes | no: bend_normals (PSNR 142.13 dB), bend_points (PSNR 159.24 dB), clay_field (PSNR 219.12 dB), clay_mesh_ids (PSNR None dB), clay_mesh_points (PSNR 76.78 dB), cloth (PSNR 45.33 dB), picture_fill (PSNR 148.1 dB), picture_sharpen (PSNR 152.91 dB) |
