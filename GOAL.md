GOAL: Radiance serves the DeepSeek-V4.1 Flash abliterated daily on the Mac Studio (M5 Ultra, Metal) — replacing TensorFold, which stays sole Mac inference on :8000 until the parity gate passes. Line: branch mac/metal (worktree ~/llms/research/radiance-mac) from base/daily-574b1750.

Measured context (2026-12-18 research synthesis):
- ~80% of Radiance is portable C++ (core/, arch/deepseek41, abi/). The device seam is DeviceBackend in core/device: dispatch.cpp select_backend() picks AQL -> host-beside-HIP -> host. No Metal code exists in the tree.
- Hard cost: Metal ports of the DeepSeek-41 rows in libr4d/r4d_ds41_*.hip (AMDGCN/WMMA/asm), one Metal DeviceBackend, and a Mac CMake path. TensorFold's zig/kernels/metal/deepseek_v41/*.metal is the reference kernel set (657 .metal, engines mlx_tf/vulkan_tf; hlabs@192.168.1.165:~/ai/tools/TensorFold-src).
- libavx is x86_64 only. Mac host-only CMake config passes (-DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF); the host build fails on a handful of portability points (json.h int64 ctors, MODULE plugin link, cputail/xprefetch x86 blocks, pthread_setname_np arity, sigtimedwait).
- AMD daily :8010 runs 574b1750; do not touch it.

Steps:
1. 70-mac-host-build: host-only build green on the Mac (Apple clang, make); radiance --help runs there.
2. 71-metal-backend: core/device/metal.* DeviceBackend (unified=1, vram ledger = RAM, queue/buffers/events), select_backend() probe, RAD_WITH_METAL CMake (Metal + Foundation).
3. 72-metal-libref-kbench: rad-kbench --all-rows runs on the Mac on the libref oracle path.
4. 73-75 Metal DS41 rows, TensorFold kernels as the example: embed_lookup, gemm_nt, logits_gemm; attn_sparse_sink, qsa_work/softmax_pool, indexer, mhc_*, ds41_rope_rows, kv_store; MoE rows + mxfp4/fp8 decode, drafter, Engram.
5. 76-metal-serve: world_size 1 collective collapse, Mac weight path from the abliterated tree, one-request serve smoke, bench vs TensorFold; cutover from :8000 only on a passing comparison.

Standing orders: harbor gate radiance-mac --repo <worktree> before first edit and after last; evidence only; one slice at a time on night/<slug> off mac/metal; TensorFold :8000 and the AMD daily :8010 stay untouched; no GPU/hip work on the Mac while TensorFold serves; every Metal kernel reads its TensorFold example first.

DONE WHEN:
CHECK: bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo .
CHECK: scripts/mac/mac-smoke.sh
