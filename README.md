# CWM-CacheOS: Game-Engine-Grade Tiered DiT Layer Caching and Universal Feature-Space Adaptation for Real-Time Code World Models

<p align="center">
  <strong>Yichen Gong</strong>
</p>

<p align="center">
  <a href="https://yichenbc.github.io/cwm-cacheos/"><img src="https://img.shields.io/badge/Project%20Page-Interactive%203--Way%20Demos-0a7ea4?style=for-the-badge&logo=googlechrome" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/Paper-Coming%20Soon-b31b1b?style=for-the-badge&logo=arxiv" alt="Paper Coming Soon">
  <img src="https://img.shields.io/badge/Code%20%26%20Weights-Coming%20Upon%20Publication-4b5563?style=for-the-badge&logo=github" alt="Code Coming Soon">
</p>

> **Interactive 3-Way Video Demos (`Baseline` | `Ours Training-Free` | `Ours Universal CWM-CacheOS+`) & Benchmark Figures:**  
> 👉 **[https://yichenbc.github.io/cwm-cacheos/](https://yichenbc.github.io/cwm-cacheos/)** · *Technical paper & source code coming soon.*

---

## Overview

**CWM-CacheOS** is a game-engine-grade execution-state caching system for **Code World Models (CWMs)**—neural renderers coupled with a deterministic 3D engine providing exact 6-DoF camera poses, metric Z-depth, dynamic entity masks, and sprite VFX. Unlike pure-video step-skipping caches (TeaCache, TaylorSeer) that degrade sharpness or collapse on 4-step distilled causal CWMs, **CWM-CacheOS** caches the first 80% of DiT layers on static background tokens across a **3-tier FP8 memory hierarchy** (`L0 Hot VRAM ↔ L1 Pinned CPU RAM ↔ L2 NVMe Disk`, `0.0 ms` async DMA stall) while executing 100% dense compute on dynamic actors, combat VFX, and the final 20% refinement layers.

### Core System Principles
1. **Dual-Side Noise-Coupling:** Static tokens are noise-coupled both before DiT forward and inside the Euler/SDE update, preserving visual fidelity across fresh random seeds (`+8.46 dB` on 28B MoE).
2. **3.5 px Sub-Token Zero-Shear Boundary:** Reusing unwarped early-layer DiT tokens strictly within `≤ 3.5 px` guarantees zero sub-token architectural shear on both 5B causal AR and 28B MoE backbones.
3. **Feature-Space Depth-Aware Alignment (`CWM-CacheOS+`):** Rather than warping entangled 3D-VAE `x0` latents across depth discontinuities, a single universal `90.6 MB` Layer-24 feature-space adapter trained across 8 diverse 3D worlds widens the safe reuse gate `3.14×` (up to `≤ 11.0 px`) on completely unseen worlds with zero chromatic halos.
4. **Exact Dense `t=0` KV Commit:** Preserving exact dense `t=0` causal KV state locks worst-tile temporal flicker to `0.98–1.14×` with zero chunk-boundary jumps.

---

## Two Complementary Editions

| Edition | Training | Safe 3D Gate | Key Verified Results (4-Gate Local Verifier + 2×-Zoomed Visual QC) |
| :--- | :---: | :---: | :--- |
| **Edition 1: `CWM-CacheOS`** (Zero-Training 3-Tier FP8 OS) | **0 steps** (Drop-in) | `≤ 3.5 px` | **3.18–3.55× E2E** on EdenLive-5B (`32.06 dB`, SSIM `0.965`); **3.28× DiT+VACE** on 28B Dual-Expert MoE Wan2.2-VACE (`+0.22–0.26` SSIM over Official TeaCache, `0.0 ms` DMA stall); **`0.00 dB` cyclic decay** across 1,680 multi-world frames |
| **Edition 2: `CWM-CacheOS+`** (Single 90.6 MB 8-World Universal Adapter) | 8 diverse 3D worlds (`0%` test worlds) | **`≤ 11.0 px`** (`3.14×` wider) | **Single universal checkpoint** (`0.4%` params, `blocks[0..23]` frozen) using Layer-24 Depth-Aware `3×3` Feature Alignment: cuts unseen `jade-duel` **13 → 7 slots (`−46%`)** with `FLK 1.14×`, `DE_CH 20.0`; unlocks pure 4-step **1.67× DiT (`FLK 1.01×`)** on unseen 6-DoF `iron-colossus` & **1.39× DiT (`FLK 1.00×`)** on unseen dark FPS `ember-den` |

---

## Headline Results & Benchmark Figures

### 1. Sub-Token Zero-Shear Boundary (`≤ 3.5 px`)
<p align="center">
  <img src="docs/assets/figs/fig1_zero_shear_law.png" alt="Figure 1: 3.5 px Sub-Token Zero-Shear Boundary" width="96%">
</p>

### 2. Edition 1 (Training-Free): 5B Causal AR & 28B Dual-Expert MoE vs. External Baselines

| Backbone · World | Method | DiT / E2E Speedup | PSNR (dB) | SSIM | Visual QC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| EdenLive-5B · Sokoban | TeaCache (CVPR'25) | 1.74× / 1.67× | 24.07 | 0.931 | Blur |
| EdenLive-5B · Sokoban | TaylorSeer (ICCV'25) | 1.33× / 1.29× | 16.34 | 0.376 | Strobe |
| **EdenLive-5B · Sokoban** | **CWM-CacheOS (1-Slot FP8)** | **3.63× / 3.18×** | **32.06** | **0.965** | ✅ **PASS (0 Ghost)** |
| **EdenLive-5B · Jade-Duel** | **CWM-CacheOS (13-Slot FP8)** | **2.52× / 2.31×** | **26.79** | **0.925** | ✅ **PASS (0 px Shear)** |
| 28B MoE VACE · Sokoban | Official DiffSynth TeaCache | 1.92× / 1.72× | 21.93 | 0.624 | Haze |
| **28B MoE VACE · Sokoban** | **CWM-CacheOS (FP8 Async DMA)** | **3.28× / 2.34×** | **23.78** | **0.841** | ✅ **PASS (+0.22 SSIM)** |
| 28B MoE VACE · Jade (Fresh Seed) | Official TeaCache (Same Seed) | 1.93× / 1.63× | 19.43 | 0.623 | VFX Blur |
| **28B MoE VACE · Jade (Fresh Seed)** | **CWM-CacheOS (Dual Coupling)** | **2.36× / 1.78×** | **21.37** | **0.881** | ✅ **PASS (+0.26 SSIM)** |

<p align="center">
  <img src="docs/assets/figs/fig2_4world_baselines_comparison.png" alt="Figure 2: 4-World Baseline Comparison" width="96%">
</p>
<p align="center">
  <img src="docs/assets/figs/fig4_cross_backbone_generality.png" alt="Figure 4: Cross-Backbone 28B MoE Generality" width="96%">
</p>

### 3. 7-Stage Multi-World Cyclic Streaming (1,680 Frames, 0.00 dB Decay)
<p align="center">
  <img src="docs/assets/figs/fig5_multizone_cyclic_and_k_ablation.png" alt="Figure 5: 7-Stage Multi-Zone Cyclic Streaming" width="96%">
</p>

<p align="center">
  <img src="docs/assets/figs/fig3_memory_and_latency.svg" alt="Figure 3: 3-Tier FP8 Memory Compression and Latency Breakdown" width="96%">
</p>

### 4. Edition 2 (Universal `CWM-CacheOS+`): Zero-Shot Unseen Worlds & Multi-Game Scaling

| Unseen World (`0%` in Training) | Operating Gate | Pose-Bank Slots / Hit | Pure 4-Step DiT / E2E | `DE_MAE` (`≤12`) | `DE_CH99` (`≤22`) | `WORST_FLK` (`≤1.35×`) | 4-Gate + 2× QC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`jade-duel`** (Bounded Arena) | `≤ 11.0 px` | **7 (−46%) / 100%** | **1.48× / 1.33×** | **8.25** | **20.0** | **1.14×** | ✅ **PASS** |
| **`iron-colossus`** (Free 6-DoF) | `≤ 7.5 px` | **14 / 100%** | **1.67× / 1.31×** | **1.85** | **7.0** | **1.01×** | ✅ **PASS** |
| **`ember-den`** (Dark 1st-Person FPS) | `≤ 7.5 px` | **15 / 100%** | **1.39× / 1.15×** | **2.43** | **8.5** | **1.00×** | ✅ **PASS** |

<p align="center">
  <img src="docs/assets/figs/fig6_universal_scaling_clean.svg" alt="Figure 6: Multi-World Generalization Scaling and Zero-Shot Performance" width="96%">
</p>

---

## Paper, Code & Weights Status

This repository hosts the **interactive 3-way side-by-side video demos** and **benchmark figures**. The full **academic paper**, standalone `cwm_cacheos` runtime package, and `90.6 MB` universal adapter weights are **coming soon**.

## Citation

```bibtex
@misc{gong2026cwmcacheos,
  title        = {CWM-CacheOS: Game-Engine-Grade Tiered DiT Layer Caching and Universal Feature-Space Adaptation for Real-Time Code World Models},
  author       = {Yichen Gong},
  year         = {2026},
  howpublished = {\url{https://yichenbc.github.io/cwm-cacheos/}}
}
```
