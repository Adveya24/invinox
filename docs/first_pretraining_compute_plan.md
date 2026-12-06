# Invinox 3.087B First-Run Feasibility & Compute Plan

**Status:** Planning document only — **no VMs, GPUs, TPUs, disks, or paid resources have been provisioned**.  
**Reference date:** 2026-12-06  
**Blocking precondition:** Project GPU SKU eligibility and billing quota in GCP project `invinox` remain unresolved and must be verified before any launch.

---

## 1. Model & Hardware Baseline

From `configs/invinox_3b.json` (verified via `scripts/count_parameters.py`):

- **Exact parameters ($N$):** `3,087,342,080` (~3.087B)
- **Layers ($L$):** 36 | **Hidden ($H$):** 2560 | **Attn heads:** 20 | **KV heads:** 4 | **Head dim:** 128
- **MLP intermediate ($I$):** 8192 (SwiGLU) | **Vocab ($V$):** 50,000 | **Context ($S$):** 4096 | **Untied embeddings**

---

## 2. Memory Estimates (Mathematical Model)

> All figures below are **mathematical estimates**, not measured cluster telemetry.

### Static Model + Optimizer + Gradient Memory (Unsharded)
Using standard BF16 mixed precision + FP32 AdamW states:
- **BF16 parameters:** $3.0873 \times 10^9 \times 2\text{ B} = 5.75\text{ GiB}$
- **BF16 gradients:** $3.0873 \times 10^9 \times 2\text{ B} = 5.75\text{ GiB}$
- **FP32 master weights:** $3.0873 \times 10^9 \times 4\text{ B} = 11.50\text{ GiB}$
- **AdamW moments ($m, v$ in FP32):** $3.0873 \times 10^9 \times 8\text{ B} = 23.00\text{ GiB}$
- **Total unsharded static state:** **$46.00\text{ GiB}$**

### Sharded Static Memory Under FSDP (`FULL_SHARD`)
- **8 GPUs (`world_size=8`):** $46.00 / 8 \approx \mathbf{5.75\text{ GiB / GPU}}$ (plus transient unsharded layer parameters & all-gather buffers ~1–2 GiB).
- **4 GPUs (`world_size=4`):** $46.00 / 4 \approx \mathbf{11.50\text{ GiB / GPU}}$.

### Activation Memory Considerations ($S = 4096$)
- **Without activation checkpointing:** Storing all intermediate SwiGLU, attention, and softmax tensors across 36 layers at $S=4096$, `micro_batch_size=1` consumes ~20–30+ GiB/GPU (and ~40–60+ GiB at `micro_batch_size=2`), easily overflowing 24 GiB GPUs.
- **With non-reentrant `TransformerBlock` activation checkpointing** (implemented in `training/trainer.py`): Only layer boundary inputs ($36 \times 4096 \times 2560 \times 2\text{ B} \approx \mathbf{0.70\text{ GiB}}$ at `micro_batch_size=1`, or **1.40 GiB** at `micro_batch_size=2`) plus 1 active layer's recomputation buffer (~1.5–2.5 GiB) and logits tensor ($B \times 4096 \times 50000 \times 4\text{ B} \approx 0.76\text{ GiB/sample}$ in FP32 loss) are live at once.
- **Colab T4 (14.5 GiB, SM 7.5) & RTX 3060 (6 GiB):** Useful for tiny-model tests only; neither has native BF16 nor sufficient VRAM/interconnect for 3B pretraining at `S=4096`.

### Mixed-Precision Requirements
- **Recommended:** Native **BF16** (`torch.bfloat16`) with FP32 loss reduction and FP32 AdamW optimizer states (avoids FP16 exponent underflow/overflow). Requires Ampere (A100), Ada (L4), or Hopper (H100) GPUs.

---

## 3. Recommended GPU Configurations

| Tier | Machine Type | GPUs / Interconnect | Native BF16 | Practicality for 3B @ $S=4096$ |
|---|---|---|---|---|
| **Minimum viable (slow, tight VRAM)** | `g2-standard-96` (8x L4 24GB) | 8x 24 GB (PCIe, no NVLink) | Yes | Tight (`micro_batch=1`, FSDP + activation ckpt); PCIe slows AllGather/ReduceScatter. |
| **Recommended balanced** | `a2-ultragpu-8g` (8x A100 80GB) | 8x 80 GB (NVLink 600 GB/s) | Yes | Very comfortable (`micro_batch=2–4`, FSDP + activation ckpt, strong MFU). |
| **Recommended high-throughput** | `a3-highgpu-8g` (8x H100 80GB) | 8x 80 GB (NVLink) | Yes | Fastest single-node option (~3.17x BF16 peak TFLOPS over A100). |

### Regional Availability (`asia-south1` Mumbai vs Fallback Regions)
Per Google Cloud GPU regions documentation (checked 2026-12-06):
- **`asia-south1` (Mumbai, matches bucket `gs://invinox-research-adveya24-2026`):**
  - L4 (`g2-standard-*`): `asia-south1-a`, `asia-south1-b`, `asia-south1-c`.
  - H100 / A3 variants: `asia-south1-b` (A3 Ultra/H100), `asia-south1-c` (A3 Edge).
  - A100 (`a2-ultragpu-*`): availability is constrained/dynamic in Mumbai; fallback APAC regions include `asia-southeast1` (Singapore) or `asia-northeast1` (Tokyo). *(Note: cross-region GCS reads from `asia-south1` incur cross-region network transfer costs; keep compute and staged shards co-located when possible.)*

---

## 4. FLOPs, Throughput Methodology & Duration Estimates

### Estimated Training FLOPs
Using the standard transformer dense training approximation $C \approx 6 N D$ (Hoffmann et al., 2022):
- **Pilot (`1.049B` tokens):** $6 \times 3.0873 \times 10^9 \times 1.0486 \times 10^9 \approx \mathbf{1.94 \times 10^{19}\text{ FLOPs}}$
- **Baseline (`20.97B` tokens):** $\approx \mathbf{3.89 \times 10^{20}\text{ FLOPs}}$
- **Chinchilla 20x (`62.91B` tokens):** $\approx \mathbf{1.17 \times 10^{21}\text{ FLOPs}}$

### Throughput Methodology
$$\text{Estimated Tokens/sec} = \frac{G \times \text{Peak BF16 FLOP/s} \times \text{MFU}}{6 N}$$
where $G$ is GPU count and $\text{MFU}$ (Model FLOPs Utilization) is assumed at **35%–45%** for FSDP with activation checkpointing on NVLink (A100: 312 TFLOPS BF16/GPU; H100: 989 TFLOPS BF16/GPU). *L4 (121 TFLOPS dense BF16 sparse-off, PCIe) typically achieves lower multi-GPU MFU (20%–30%) due to PCIe AllGather overhead.*

| Scenario | Tokens | 8x H100 @ 40% MFU | 8x A100-80GB @ 40% MFU | 8x L4 @ 25% MFU |
|---|---|---|---|---|
| **Pilot** (`invinox_3b_pilot.json`) | 1.05B | ~1.7 hrs | ~5.4 hrs | ~22.3 hrs |
| **Baseline** (`invinox_3b_baseline.json`) | 20.97B | ~34.1 hrs | ~108.1 hrs | ~446 hrs |
| **Chinchilla ~20x** (`invinox_3b_longrun.json`) | 62.91B | ~102.3 hrs | ~324.3 hrs | ~1,339 hrs |

---

## 5. Storage & Network Requirements

- **Tokenized dataset (`uint16`, 2 bytes/token):**
  - 1.05B tokens $\approx 2.10\text{ GB}$
  - 20.97B tokens $\approx 41.9\text{ GB}$
  - 62.91B tokens $\approx 125.8\text{ GB}$ (plus ~2x–3x staging space for raw + canonical JSONL during offline shard construction, or stream-and-delete intermediates).
- **Checkpoints (full unsharded FP32 optimizer + model weights):**
  - $\sim 40.25\text{ GiB}$ per full checkpoint (`BF16 model + FP32 master + Adam m/v`).
  - With `RetentionPolicy(keep_last_n=3, keep_best_k=2)` $\le 5$ retained checkpoints $\approx \mathbf{201\text{ GiB}}$ peak storage.
- **GCS Standard Storage (`asia-south1`, checked 2026-12-06):** `~$0.023 / GB-month` ($\approx \$5\text{/month}$ for 200 GiB checkpoints + $\$3\text{/month}$ for 126 GB shards). Same-region (`asia-south1`) VM-to-GCS traffic avoids cross-region egress fees; cross-region pulls from `asia-south1` incur GCP egress charges.

---

## 6. Cost Scenarios (Official Reference Rates, Checked 2026-12-06)

> Rates below use baseline US/APAC reference pricing from Google Cloud Pricing pages (`cloud.google.com/compute/gpus-pricing`, `cloud.google.com/tpu/pricing`). Live regional rates and Spot preemption risk vary; **do not assume trial credits cover a baseline or long-run pretraining job**.

| Node | Reference On-Demand Rate | Reference Spot / Flex-Start Rate | Pilot (~1.05B tok) Est. | Baseline (~21B tok) Est. | Chinchilla ~20x (~62.9B tok) Est. |
|---|---|---|---|---|---|
| `g2-standard-96` (8x L4) | ~$8.00/hr | ~$3.40–$4.50/hr (est. 8x) | ~$76–$178 | ~$1,520–$3,570 | ~$4,550–$10,710 |
| `a2-ultragpu-8g` (8x A100 80GB) | ~$40.55/hr | ~$19.20/hr | ~$104 Spot / ~$219 OD | ~$2,075 Spot / ~$4,380 OD | ~$6,225 Spot / ~$13,150 OD |
| `a3-highgpu-8g` (8x H100 80GB) | ~$88.49/hr | ~$38.32–$44.00/hr | ~$65–$75 Spot / ~$150 OD | ~$1,310–$1,500 Spot / ~$3,020 OD | ~$3,920–$4,500 Spot / ~$9,050 OD |

*(Spot runs require preemption handling via `SIGTERM` checkpointing + GCS sync; add 10%–20% contingency for preemption restarts and evaluation overhead.)*

---

## 7. GPU vs. TPU Recommendation

- **Cloud TPU pricing reference (2026-12-06):** TPU v5e ($1.20/chip-hr OD, $0.60/chip-hr DWS Flex-start in US regions; ~$1.56 OD in `asia-southeast1`), Trillium TPU v6e ($2.70/chip-hr OD, $1.35/chip-hr DWS Flex-start).
- **Recommendation:** **Use GPUs (`a2-ultragpu-8g` or `a3-highgpu-8g` with PyTorch FSDP + BF16)** for the first pilot and baseline runs.
  - **Why:** Invinox's model, SDPA attention, DataLoader, activation checkpointing, and checkpoint format are pure PyTorch (`torch 2.14` + FSDP). Switching to Cloud TPUs requires migrating the training loop to `torch_xla` / SPMD or JAX, re-validating numerical parity, and cross-region data staging (`asia-south1` lacks TPU pods).

---

## 8. Recommended First Pilot

Run `configs/training/invinox_3b_pilot.json` (**1.049B tokens, 500 steps**) ONLY after all blockers clear:
1. Confirms real cluster MFU, tokens/sec, peak VRAM, and thermal/OOM headroom.
2. Verifies loss curve descent, gradient norms, and `SIGTERM` -> GCS checkpoint -> resume parity.
3. Measures exact wall-clock cost per 1B tokens before authorizing the 21B baseline or 63B long run.

---

## 9. Quota & Billing Verification Checklist (Blocking)

- [ ] Confirm active paid billing account linked to GCP project `invinox` (trial credit limits verified).
- [ ] Check regional GPU quota (`NVIDIA_H100_GPUS`, `NVIDIA_A100_80GB_GPUS`, or `NVIDIA_L4_GPUS` >= 8, plus Spot/Preemptible quota) in target region without provisioning.
- [ ] Verify service account `invinox-trainer@invinox.iam.gserviceaccount.com` holds minimum role `roles/storage.objectUser` on `gs://invinox-research-adveya24-2026` (no broad `Owner` role).
- [ ] Run a 15-minute quota + GCS write test ONLY after owner authorization.
