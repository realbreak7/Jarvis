# Performance reporting

Performance depends on the local GPU, model quantization, driver, audio device, and context size. This repository contains no host measurements.

`scripts/perf_audit.py` can probe a locally running llama-server. Record results outside the repository unless they are reviewed for publication. If `nvidia-smi` fails, report that failure instead of inventing VRAM numbers.
