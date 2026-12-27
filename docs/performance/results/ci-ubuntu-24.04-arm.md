<!-- GitHub Actions run 52095867637, commit 6673662, job compare (ubuntu-24.04-arm). Copied from the job log. -->
### compilers-ubuntu-24: aarch64, aarch64, 4 CPUs

| Metric | gcc | clang | ftlc |
|---|---|---|---|
| Compiler | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 | Ubuntu clang version 18.1.3 (1ubuntu1) | ftlc 0.4.26 (a64-linux, experimental) |
| Clean build, harness (s, median) | 6.717 | 5.743 | 0.088 |
| Clean build, shared library (s) | 5.325 | 4.643 | unsupported |
| Incremental build (s) | 1.513 | 1.113 | 0.101 |
| Shared library size | 146.5 KiB | 146.2 KiB | n/a |
| Harness size (stripped) | 194.1 KiB | 130.8 KiB | 216.6 KiB |
| Start-up (ms) | 33.0 | 38.0 | 52.8 |
| Peak RAM (MiB) | 16.5 | 16.4 | 28.0 |
| cloth (ms, median / p95) | 41.7 / 41.8 | 43.5 / 43.5 | 70.4 / 70.5 |
| bend (ms, median / p95) | 5.4 / 5.4 | 6.6 / 6.6 | 8.9 / 8.9 |
| picture_fill (ms, median / p95) | 23.0 / 23.1 | 22.9 / 23.4 | 25.8 / 26.3 |
| picture_sharpen (ms, median / p95) | 24.1 / 24.3 | 26.6 / 28.5 | 30.1 / 30.5 |
| clay_mesh (ms, median / p95) | 12.6 / 12.6 | 14.0 / 14.3 | 17.7 / 19.2 |
| clay_field (ms, median / p95) | 14.2 / 14.3 | 13.3 / 13.3 | 14.8 / 15.0 |
| Outputs equal to reference | yes | no: bend_normals (PSNR 149.68 dB), bend_points (PSNR 173.96 dB), clay_field (PSNR 235.93 dB), clay_mesh_ids (PSNR None dB), clay_mesh_points (PSNR 70.97 dB), cloth (PSNR 44.87 dB), picture_fill (PSNR 148.99 dB) | no: bend_normals (PSNR 142.06 dB), bend_points (PSNR 159.2 dB), clay_field (PSNR 219.12 dB), clay_mesh_ids (PSNR None dB), clay_mesh_points (PSNR 72.3 dB), cloth (PSNR 45.88 dB), picture_fill (PSNR 153.88 dB), picture_sharpen (PSNR 152.91 dB) |
