# RendererOS-Cache: Tiered DiT Caching for Real-Time Code World Models

<p align="center">
  <strong>Yichen Gong<sup>*</sup>, Ziyang Zhang<sup>*</sup></strong><br>
  <em><sup>*</sup>Equal contribution</em> · <a href="https://renderos.dev">renderos.dev</a>
</p>

<p align="center">
  <a href="https://renderos.dev/blog.html"><img src="https://img.shields.io/badge/Official%20Blog-Interactive%20Speed--Race%20Demos-0a7ea4?style=for-the-badge&logo=safari" alt="Official Blog"></a>
  <a href="https://renderos.dev"><img src="https://img.shields.io/badge/Website-renderos.dev-111827?style=for-the-badge&logo=googlechrome" alt="renderos.dev"></a>
  <img src="https://img.shields.io/badge/Paper-Coming%20Soon-b31b1b?style=for-the-badge&logo=arxiv" alt="Paper Coming Soon">
  <img src="https://img.shields.io/badge/Code%20%26%20Weights-Coming%20Upon%20Publication-4b5563?style=for-the-badge&logo=github" alt="Code Coming Soon">
</p>

> **Official Engineering Blog & Interactive Real-Time Speedup Race (`5B Causal AR` · `28B MoE` · `M2R Surface-Memory` · `3D Dynamic Destruction`):**  
> **[https://renderos.dev/blog.html](https://renderos.dev/blog.html)** · *Technical paper, runtime package, and universal adapter weights coming soon.*

<p align="center">
  <img src="docs/assets/figs/fig1_teaser_fps.svg" alt="Figure 1: Wall-Clock Speedup Filmstrip, Hardware-Normalized Throughput, and Speed-Fidelity Frontier" width="98%">
</p>

---

## Overview

Interactive neural world models built on Diffusion Transformers (DiTs) achieve compelling visual realism, yet real-time 720p synthesis remains compute- and memory-bound even after 4-step distillation. Existing video diffusion caches (TeaCache, TaylorSeer, DeepCache) skip or extrapolate across denoising timesteps—which breaks under steep 4-step rectified-flow curvature, blurring textures or erasing dynamic combat VFX, while remaining completely oblivious to revisited 3D viewpoints.

**RendererOS-Cache** introduces an orthogonal acceleration axis for **Code World Models (CWMs)**—neural renderers coupled with a deterministic 3D simulation engine exposing exact sub-millisecond 3D telemetry (6-DoF camera poses, metric Z-depth, dynamic entity masks, sprite/particle VFX regions, and 64-bit `geo_ver` structural version counters). Instead of skipping denoising steps, **RendererOS-Cache** caches early-layer DiT execution state (the first 80% of blocks) on verified static background tokens across a **three-tier FP8 memory hierarchy** (`TieredCachePool`: `L0 Hot VRAM ↔ L1 Pinned CPU RAM ↔ L2 NVMe Disk`, `0.0 ms` async CUDA DMA stall), while executing all denoising steps densely on dynamic actors, combat VFX, and the final 20% full-frame refinement blocks.

<p align="center">
  <img src="docs/assets/figs/fig2_architecture_overview.svg" alt="Figure 2: End-to-End Architecture Overview of RendererOS-Cache and RendererOS-Cache+" width="98%">
</p>

### Core Design Principles
1. **Dual-Side Noise-Coupling:** Static tokens remain coupled to their cached Pose Slot's noise trajectory both prior to DiT forward evaluation and inside the Euler/SDE update, preserving cross-seed invariance (`+8.46 dB` on 28B MoE under fresh random seeds).
2. **Sub-Token Zero-Shear Geometry (`≤ 3.5 px`) & Full FP8 Static-KV Context:** Exact `<0.1 ms` GPU Z-buffer reprojection gates zero-training reuse strictly within `≤ 3.5 px` (`32×32` patch sub-token bound), while passing cached FP8 static K/V context to active dynamic queries in early blocks eliminates boundary seams (`+4.0–5.6 dB` background PSNR).
3. **3-Tier FP8 `TieredCachePool`, Exact Dense `t=0` KV Commit & `O(1)` Dirty-Bit Invalidation:** Compressing Pose Slots to FP8 E4M3 (`1.94 GB/slot`, `0.00 dB` loss) cuts peak VRAM `6.0×` (`276 → 46.3 GB`, comfortably beneath an `80 GB` single-GPU ceiling) with `0.0 ms` double-buffered DMA stall. Exact dense `t=0` KV commit locks temporal stability at `0.98–1.14×`, while `0.0015 ms` `O(1)` `geo_ver` Dirty-Bit invalidation (+ 3-chunk causal-KV flush cooldown on sliding-window AR backbones) cleanly handles permanent 3D architectural demolition with zero phantom ghosting.
4. **Zero-Warp Depth-Aware Feature Alignment (`RendererOS-Cache+`):** Rather than warping entangled `32×32×4` 3D-VAE `x0` latents across depth discontinuities (which causes `DE_CH99 = 33.5` rainbow halos), a single universal `90.6 MB` (`0.4%` params) Layer-24 depth-gated `3×3` feature adapter trained across 8 diverse 3D worlds generalizes strictly zero-shot to unseen worlds, widening the safe gate `3.14×` (up to `≤ 11.0 px`) and cutting arena slots and pre-load time by `46%`.

<p align="center">
  <img src="docs/assets/figs/fig3_zero_shear_law.svg" alt="Figure 3: Sub-Token Zero-Shear Geometry Bound" width="82%">
</p>

---

## Two Complementary Editions

| Edition | Training | Safe 3D Gate | Key Verified Results (Hardware-Normalized + 4-Gate Verifier + 2×-Zoomed Visual QC) |
| :--- | :---: | :---: | :--- |
| **`RendererOS-Cache`** (Zero-Training 3-Tier FP8 Runtime) | **0 steps** (Drop-in) | `≤ 3.5 px` | **3.18–3.55× E2E** (`−72%` DiT TFLOPs, `4.7 → 15.1 FPS / 100 BF16 TFLOPS`, `32.06 dB`, `0.965` SSIM) on 4-step 5B AR; **3.28× DiT** (`−70%` DiT TFLOPs, `+0.22–0.26` SSIM over Official TeaCache, `0.0 ms` DMA stall) on 28B MoE; **2.90–3.04× DiT** orthogonal `TeaCache × RendererOS-Cache` stack on 14-step M2R Surface-Memory CWM; **`0.00 dB` cyclic decay** across 1,680 frames; **`O(1)` Dirty-Bit** (`2.35–3.29×` post-destruction speedup, zero ghost walls/pillars) |
| **`RendererOS-Cache+`** (Single 90.6 MB 8-World Universal Adapter) | 8 diverse 3D worlds (`0%` test worlds) | **`≤ 11.0 px`** (`3.14×` wider) | **Single universal checkpoint** (`0.4%` params, `blocks[0..23]` frozen): cuts unseen `jade-duel` **13 → 7 slots (`−46%`, `~5.4 s` NVMe load)** with `FLK 1.14×`, `DE_CH99 20.0`; unlocks pure 4-step **1.67× DiT (`FLK 1.01×`)** on unseen 6-DoF `iron-colossus` & **1.39× DiT (`FLK 1.00×`)** on unseen dark FPS `ember-den` |

---

## Headline Benchmarks & Figures

All evaluations run on a single datacenter GPU and are reported hardware-agnostically via **relative wall-clock speedup**, **DiT TFLOPs reduction**, and **720p throughput normalized per 100 BF16 TFLOPS**.

### 1. Cross-Backbone Speed & Fidelity vs. External Diffusion Caches (5B AR & 28B MoE)

| Backbone · World | Method | DiT / E2E Speedup | Norm. FPS / 100 TFLOPS | PSNR (dB) | SSIM | DINOv2 | Visual QC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 5B AR · Sokoban | TeaCache (CVPR'25) | 1.74× / 1.67× | 7.9 | 24.07 | 0.931 | 0.993 | Blur |
| 5B AR · Sokoban | TaylorSeer (ICCV'25) | 1.33× / 1.29× | 6.1 | 16.34 | 0.376 | 0.590 | Strobe |
| **5B AR · Sokoban** | **RendererOS-Cache (1-Slot FP8)** | **3.63× / 3.18×** | **4.7 → 15.1** | **32.06** | **0.965** | **0.991** | **PASS (0 Ghost)** |
| 5B AR · Jade-Duel | Blind DeepCache (CVPR'24) | 1.88× / 1.72× | 7.4 | 18.49 | 0.585 | 0.988 | Pillar Shear |
| **5B AR · Jade-Duel** | **RendererOS-Cache (13-Slot FP8)** | **2.52× / 2.31×** | **4.3 → 9.9** | **26.79** | **0.925** | **0.981** | **PASS (0 px Shear)** |
| 28B MoE · Sokoban | Official DiffSynth TeaCache | 1.92× / 1.72× | — | 21.93 | 0.624 | 0.873 | Haze |
| **28B MoE · Sokoban** | **RendererOS-Cache (0.0 ms DMA)** | **3.28× / 2.34×** | `−70%` DiT TFLOPs | **23.78** | **0.841** | **0.875** | **PASS (+0.22 SSIM)** |
| 28B MoE · Jade (Seed) | Official TeaCache (Same Seed) | 1.93× / 1.63× | — | 19.43 | 0.623 | 0.908 | VFX Blur |
| **28B MoE · Jade (Seed)** | **RendererOS-Cache (Dual Coupling)** | **2.36× / 1.78×** | `−58%` DiT TFLOPs | **21.37** | **0.881** | **0.950** | **PASS (+0.26 SSIM)** |

<p align="center">
  <img src="docs/assets/figs/fig4_qualitative_visuals.svg" alt="Figure 4: Qualitative Comparisons Across 28B Dual-Expert MoE and Three Unseen 5B Worlds" width="98%">
</p>

<p align="center">
  <img src="docs/assets/figs/fig5_memory_and_latency.svg" alt="Figure 5: Three-Tier FP8 Memory Compression and End-to-End Compute Profile" width="96%">
</p>

---

### 2. "Faster As You Play" (0s Loading Screen) & Per-Game NVMe Level Pre-Load

Players can either enter a fresh world with **0 seconds of loading screen** (unseen viewpoints render densely and bake asynchronously at `+3.0%` overhead while revisited viewpoints accelerate monotonically from `1.00× → 2.31–3.55×`), or **pre-load a persisted level from L2 NVMe** for instant peak speed from Frame 1 (`0.0–3.1 ms` in-game `L1 → L0` async DMA swap):

| World / Mode | Pose Slots | FP8 Pool Size | Online Warmup (`0 s` Load Screen) | Offline NVMe Pre-Load | Steady Speedup |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`warehouse-sokoban`** (Zero-Train) | 1 | 1.9 GB | `0 s` (`2.63×` avg already on Visit 1) | `0.82–0.94 s` | **3.18–3.55× E2E** |
| **`jade-duel`** (Zero-Train) | 13 | 25.2 GB | `0 s` (`~25 s` exploration → 100% hit) | `10.06 s` (`2–3 s` w/ `mmap`*) | **2.31× E2E** |
| **`jade-duel`** (**RendererOS-Cache+**) | **7 (−46%)** | **13.6 GB** | **`0 s` (`~13 s` exploration → 100% hit)** | **`~5.4 s` (`1–2 s` w/ `mmap`*)** | **1.48× Pure 4S DiT** |
| **`iron-colossus`** (**RendererOS-Cache+**) | 14 | 27.2 GB | `0 s` (progressive online warmup) | `~10.8 s` (`2–3 s` w/ `mmap`*) | **1.67× Pure 4S DiT** |
| **`ember-den`** (**RendererOS-Cache+**) | 15 | 29.1 GB | `0 s` (progressive online warmup) | `~11.6 s` (`2–3 s` w/ `mmap`*) | **1.39× Pure 4S DiT** |

*\*Projected with zero-copy `mmap`/`safetensors` on Gen4/5 NVMe (`7–14 GB/s`). Across a 7-stage, 1,680-frame cyclic multi-world stress test (`Zone A → B → A → B → C → A → B`), `TieredCachePool` sustains **0.00 dB cyclic quality decay** with peak VRAM strictly bounded at `35.5 GB`.*

<p align="center">
  <img src="docs/assets/figs/fig6_warmup_and_cyclic.svg" alt="Figure 6: Progressive Online Warmup and 7-Stage Multi-World Cyclic Streaming" width="96%">
</p>

---

### 3. Universal Zero-Shot Generalization (`RendererOS-Cache+`) & Multi-World Scaling

| Unseen World (`0%` in Training) | Operating Gate | Pose-Bank Slots / Hit | Pure 4-Step DiT / E2E | `DE_MAE` (`≤12`) | `DE_CH99` (`≤22`) | `WORST_FLK` (`≤1.35×`) | 4-Gate + 2× QC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`jade-duel`** (Bounded Arena) | `≤ 11.0 px` | **7 (−46%) / 100%** | **1.48× / 1.33×** | **8.25** | **20.0** | **1.14×** | **PASS** |
| **`iron-colossus`** (Free 6-DoF) | `≤ 7.5 px` | **14 / 100%** | **1.67× / 1.31×** | **1.85** | **7.0** | **1.01×** | **PASS** |
| **`ember-den`** (Dark 1st-Person FPS) | `≤ 7.5 px` | **15 / 100%** | **1.39× / 1.15×** | **2.43** | **8.5** | **1.00×** | **PASS** |

<p align="center">
  <img src="docs/assets/figs/fig8_universal_scaling_clean.svg" alt="Figure 7: Multi-World Generalization Scaling and Zero-Shot Performance" width="96%">
</p>

---

### 4. Third-Backbone M2R Surface-Memory Synergy & Real 3D Dynamic Structural Destruction

| Evaluation Regime & Backbone | Method / Variant | DiT Speedup | Full SSIM | BG / Destroyed-ROI PSNR | Key Fidelity / Identity Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **M2R-5B** · 4-Entity Unseen Hot-Swap (`val_0008`, 1K Vault) | Pure **RendererOS-Cache** (`K=24/30`) | **1.49×** | **0.972** | **32.74 dB** (BG) | Unseen 1K-asset DINOv2 Top-1 **50%** (vs 40% Ref), Top-5 **100%** |
| **M2R-5B** · 4-Entity Unseen Hot-Swap (`val_0000` / `0008`) | **Orthogonal `TeaCache × RendererOS-Cache`** | **2.90–3.04×** | **0.971** | **30.12–33.08 dB** (BG) | Multiplicative stacking; zero tile-grout boundary seam |
| **M2R-5B** · 25-Entity Dense Crowd (`val_0001`, 70% Screen) | **Orthogonal `TeaCache × RendererOS-Cache`** | **2.19×** | **0.985** | **30.93 dB** (BG) | Holds >2.1× speedup even under heavy 25-entity crowd occlusion |
| **28B MoE** · Sokoban (17 Interior Walls Demolished) | Naive Static Cache / Partial `\|ΔZ\|` Mask | — | 0.732 | 15.44 / 14.72 dB (ROI) | **FAIL:** Solid phantom ghost walls & global self-attention shadow leak |
| **28B MoE** · Sokoban (17 Interior Walls Demolished) | **RendererOS-Cache `O(1)` Dirty-Bit (`0.0015 ms`)** | **3.29×** | **0.873** | **21.36 dB (`+5.92 dB`)** | **PASS:** Zero phantom walls (`−68%` MAE), `0.04 ms` DMA stall |
| **28B MoE** · Jade-Duel (Left 2 Red Pillars Demolished) | **RendererOS-Cache `O(1)` Dirty-Bit (`0.0015 ms`)** | **2.35×** | **0.655** | **16.11 dB (`+6.08 dB`)** | **PASS:** Zero red ghost pillars (`−56%` MAE, `+0.275` SSIM) vs 10.03 dB Naive |
| **5B Causal AR** · Sokoban (241f Continuous Wall Demolition) | **RendererOS-Cache `O(1)` Dirty-Bit + 3-Chunk KV Flush** | **2.04×** (4S) | **0.978** | **34.30 dB Full (`+6.68 dB` ROI)** | **PASS:** Zero chunk-rate transition flicker; 100% solid crates |

---

## Engineering Boundaries & FAQ

- **What about straight-line open-world traversal with zero viewpoint revisiting?** Spatial caching exploits spatiotemporal locality (arenas, hubs, corridors, dungeons, RTS/isometric maps). Even on strictly novel 6-DoF paths (`iron-colossus`, `ember-den`), universal `RendererOS-Cache+` sustains **`1.39–1.67×` pure 4-step DiT speedup** with `1.00–1.01×` stability, rising automatically to `2.31–3.55×` whenever sectors are revisited.
- **Do dynamic combat VFX or destructible buildings break the cache?** Fast actors and particle/sprite VFX run all denoising steps densely across all layers plus the final 20% full-frame refinement blocks, preserving crisp shadows and lighting. When permanent architecture is demolished, checking the 3D engine's `geo_ver` counter in `0.0015 ms` (`O(1)`) triggers a single clean re-bake (+ a 3-chunk causal-KV window flush on sliding-window AR backbones) and immediately restores full cached speedup with zero phantom ghosts.
- **How does `RendererOS-Cache` relate to step distillation, TeaCache, or Flash/SageAttention?** They are orthogonal: our 5B AR renderer is *already* 4-step distilled (where step-skipping fails), and on multi-step renderers (14-step M2R) `RendererOS-Cache` stacks multiplicatively with TeaCache (`2.90–3.04×`) as well as low-bit attention kernels.

---

## Paper, Code & Weights Status

Interactive **Dual-Mode Speed-Race & 1:1 Quality-Sync video demos** are live on the official RenderOS blog at **[https://renderos.dev/blog.html](https://renderos.dev/blog.html)**. The full **technical paper**, standalone `rendereros_cache` runtime library, and `90.6 MB` universal `RendererOS-Cache+` checkpoint are **coming soon**.

## Citation

```bibtex
@article{gong2026rendereroscache,
  title   = {RendererOS-Cache: Tiered DiT Caching for Real-Time Code World Models},
  author  = {Gong, Yichen and Zhang, Ziyang},
  note    = {Equal contribution},
  journal = {RenderOS Technical Report (renderos.dev)},
  year    = {2026},
  url     = {https://renderos.dev/blog.html}
}
```

## Copyright

© 2026 RenderOS (Yichen Gong & Ziyang Zhang). All rights reserved. Code and model weight licensing terms will be published alongside the upcoming release.
