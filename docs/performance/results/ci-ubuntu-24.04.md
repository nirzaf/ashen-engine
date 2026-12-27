<!-- GitHub Actions run 52095867637, commit 6673662, job compare (ubuntu-24.04). Copied from the job log. -->
### compilers-ubuntu-24: x86_64, AMD EPYC 9V74 80-Core Processor, 4 CPUs

| Metric | gcc | clang | ftlc | ftlc-haswell |
|---|---|---|---|---|
| Compiler | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 | Ubuntu clang version 18.1.3 (1ubuntu1) | ftlc 0.4.26 (x64-linux) | ftlc 0.4.26 (x64-linux) |
| Clean build, harness (s, median) | 5.494 | 4.876 | 0.131 | 0.109 |
| Clean build, shared library (s) | 4.470 | 3.839 | unsupported | unsupported |
| Incremental build (s) | 1.288 | 0.979 | 0.141 | 0.119 |
| Shared library size | 180.5 KiB | 138.9 KiB | n/a | n/a |
| Harness size (stripped) | 198.4 KiB | 158.9 KiB | 277.2 KiB | 243.2 KiB |
| Start-up (ms) | 33.9 | 39.4 | 39.2 | 36.3 |
| Peak RAM (MiB) | 17.1 | 17.0 | 28.1 | 27.9 |
| cloth (ms, median / p95) | 44.5 / 44.6 | 43.7 / 43.8 | 83.9 / 83.9 | 79.7 / 79.7 |
| bend (ms, median / p95) | 9.1 / 9.1 | 10.4 / 10.5 | 12.3 / 12.7 | 11.4 / 11.4 |
| picture_fill (ms, median / p95) | 32.1 / 32.1 | 34.1 / 34.5 | 34.1 / 34.5 | 29.5 / 30.9 |
| picture_sharpen (ms, median / p95) | 37.6 / 37.7 | 35.5 / 43.5 | 52.5 / 52.6 | 39.3 / 43.6 |
| clay_mesh (ms, median / p95) | 23.0 / 23.1 | 18.0 / 18.5 | 26.3 / 26.4 | 24.6 / 24.7 |
| clay_field (ms, median / p95) | 17.7 / 17.7 | 16.8 / 16.9 | 19.1 / 20.8 | 17.7 / 17.8 |
| Outputs equal to reference | yes | yes | no: picture_sharpen (PSNR 205.75 dB) | no: picture_sharpen (PSNR 205.75 dB) |
