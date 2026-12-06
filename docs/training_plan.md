# Invinox Training Plan

## Current hardware milestone

The miniature Invinox model has completed a CUDA forward pass, next-token loss calculation, backward pass and one AdamW optimizer update on a Colab NVIDIA Tesla T4.

The T4 reports compute capability 7.5 and does not provide native BF16 Tensor Core arithmetic. Use FP16 autocast and gradient scaling for T4 experiments.

## Synthetic training test

`training/synthetic_smoke_train.py` is a mechanics test using a predictable repeating token cycle. It verifies an end-to-end training loop, AdamW, warmup/cosine learning-rate schedule, gradient clipping, validation loss, and checkpoint writing.

It does not train language knowledge, does not use a real corpus, and must not be described as Invinox pretraining.

## Before real pretraining

1. Finalize the model architecture and count its instantiated parameters.
2. Profile memory, throughput and numerical stability on available accelerators.
3. Finalize the user-approved dataset manifest and review source licences and terms.
4. Build tokenized shards with reproducible provenance and train/validation/test splits.
5. Implement distributed training, gradient accumulation, activation checkpointing and resumable distributed checkpoints.
6. Define optimizer, learning-rate schedule, batch/token budget and evaluation cadence based on measured hardware performance.
7. Run short controlled training experiments and verify loss curves and checkpoint restoration.
8. Estimate full-run GPU-hours and cost before provisioning a large cluster.

## Important hardware constraint

The Colab T4 is for development and benchmarking only. It is not the target for full 3B+ parameter training. The full model will require a memory- and throughput-appropriate multi-GPU or TPU configuration, determined by measured profiling and budget.

## Data governance

No real dataset may enter the pretraining data pipeline until the user has selected the desired subject areas and explicitly approved each candidate dataset after reviewing source, licence, terms, language coverage, size and known limitations.
