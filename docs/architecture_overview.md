# Invinox Architecture Overview

## 1. Base Model Specification (`configs/invinox_3b.json`)

- **Parameters:** `3,087,342,080` (verified via `python3 scripts/count_parameters.py`)
- **Architecture:** Decoder-only Transformer (`model/transformer.py`)
- **Layers:** 36 | **Hidden size:** 2560 | **Attention heads:** 20 | **KV heads:** 4 (GQA, group size 5) | **Head dim:** 128
- **FFN:** SwiGLU (`intermediate_size = 8192`) | **Norm:** RMSNorm (`eps = 1e-5`) | **Positional:** RoPE (`theta = 10000.0`)
- **Vocabulary:** 50,000 (Byte-level BPE, untied embeddings) | **Context length:** 4096

## 2. End-to-End Data-to-Training Pipeline

```mermaid
flowchart LR
    R["Dataset Registry\n(configs/dataset_registry.json)"] -->|"Ingestion Gate"| SR["Source Readers\n(raw_readers / retrieval_readers)"]
    SR -->|"Wikipedia AST"| WR["Wikipedia Renderer\n(wikipedia_renderer.py)"]
    SR --> CAN["Canonical JSONL"]
    WR --> CAN
    CAN --> PRIV["Privacy & URL Safety\n(data/privacy/)"]
    PRIV --> PREP["Quality Filter\n(preparation.py)"]
    PREP --> DEDUP["Exact + MinHash LSH Dedup\n(deduplication.py)"]
    DEDUP --> LID["Language ID & Balancing\n(language_id.py / language_balancing.py)"]
    LID --> TOK["Byte-Level BPE Tokenizer\n(tokenizer/build.py)"]
    TOK --> SHARDS["Packed Binary Shards\n(tokenized_shards.py)"]
    SHARDS --> DL["Memmap DataLoader\n(training/dataloader.py)"]
    DL --> TR["FSDP/DDP Trainer\n(training/trainer.py)"]
    TR --> CKPT["Atomic Checkpoints & Gated GCS\n(training/storage.py)"]
    TR --> EVAL["Evaluation Harness\n(evaluation/)"]
```

## 3. Governance & Fail-Closed Gates

- **Registry Gate (`data/registry.py`):** Blocks ingestion and training unless rights clearance, immutable pinning, acquisition manifest SHA-256, and ingestion audit are recorded.
- **Privacy Hold (`PRIVACY_HOLD_DATASETS`):** `phishing-email-curated` stays disabled pending rights and privacy review.
- **Structured Retrieval Isolation:** `cisa-kev`, `nist-nvd`, `data-gov-in`, `world-bank-open-data` are routed through `data/retrieval_readers.py` (`structured_retrieval_only=True`) and rejected by text pretraining preparation.
- **Launch Gate (`scripts/training_readiness.py` & `scripts/train_invinox.py`):** Distinguishes code readiness from data, rights, and compute readiness; refuses execution unless `--confirm-pretraining` and enabled/approved configs match.
