# Invinox Product Behaviour & Engineering Specification

**Status:** Approved product requirements; implementation pending  
**Project:** Invinox  
**Model target:** 3B+ parameter language model trained from random initialization  
**Last updated:** 2026-12-06

This document records the intended user-facing behaviour and engineering requirements for Invinox. It is a design specification, not a claim that the features are already implemented.

## 1. Product vision

Invinox is intended to be an independent, general-purpose AI assistant with a locally usable offline mode and an internet-connected research mode. Its capabilities should include general knowledge, history, science, space, politics, programming, technology and evidence-based verification of claims such as job and internship listings.

The 3B+ parameter language model is the core language component. It will be complemented by retrieval, search, verification, local inference and supporting software. The base model alone should not be represented as having live internet access or guaranteed factual accuracy.

## 2. Required operating modes

### 2.1 Offline mode

When the user selects or the application detects offline operation:

- Run inference using a locally available Invinox model release.
- Use only locally available files, indexes and cached sources.
- Do not attempt network requests.
- When the model does not know an answer, provide its best educated estimate when useful.
- Clearly label estimates, uncertainty and assumptions; distinguish recalled information from inference.
- Never invent sources, citations, live facts or verification results.
- Where an answer depends on information that may have changed, state that it could be out of date and explain that live verification is unavailable offline.

Offline functionality requires the user to have a local inference-compatible model artifact and any desired local knowledge index. Training checkpoints and the full training corpus may remain in Google Cloud; they are not automatically available offline.

### 2.2 Online mode

When internet connectivity is available, Invinox should search automatically when the query is time-sensitive, concerns changing facts, asks about recent/current information, requires external verification, or when the model's confidence is insufficient for a consequential factual answer.

Online behaviour:

- Search before answering when freshness or external evidence materially matters.
- Prefer primary and authoritative sources, then corroborate with independent reliable sources.
- Provide source links/citations for material claims derived from search.
- Identify publication dates and, where relevant, distinguish the date an event occurred from the date a source reported it.
- Make clear when sources disagree, evidence is incomplete, or a claim cannot be verified.
- Do not present search snippets or a single weak source as conclusive proof.
- If search is unavailable or fails, say so and fall back transparently rather than pretending that a live check occurred.

For ordinary stable questions that can be answered reliably from the model's knowledge, automatic search is not required unless the query or uncertainty makes external evidence useful.

## 3. Evidence and verification requirements

Verification is a core product capability and must use a strict evidence-first approach.

For claims, news, organisations, businesses, job posts and internship listings:

1. Identify the exact claim and the entity being checked.
2. Find the original or official source where possible.
3. Check dates, identity, domain names, contact details and consistency across records.
4. Seek corroboration from multiple independent sources when the claim is consequential.
5. Distinguish an official source from a third-party repost, aggregator, user comment or scraped copy.
6. Record the evidence supporting and contradicting the claim.
7. State what was checked, what was not accessible, and what remains uncertain.
8. Never equate absence of evidence with evidence of fraud.

### 3.1 Internship and job scam verification

The verification engine should be designed to inspect:

- Whether the employer and its official domain can be identified.
- Whether the role appears on the employer's official careers site or another credible original source.
- Whether recruiter email addresses and application URLs match the claimed organisation.
- Whether the listing's role, location, compensation, dates and requirements are consistent across sources.
- Whether applicants are asked for registration fees, deposits, training fees or other suspicious payments.
- Whether the listing uses impersonation, urgency, unverifiable contacts or misleading claims.
- Whether available company registration or other official records support the claimed identity, where applicable.

Suggested result labels:

- **Verified:** strong, relevant evidence from authoritative sources supports the listing.
- **Likely legitimate:** substantial supporting evidence exists, but some details remain unchecked.
- **Unverified:** evidence is insufficient to reach a reliable conclusion.
- **Suspicious:** one or more material warning signs require caution.
- **Likely fraudulent:** strong evidence supports impersonation, deception or fraudulent conduct.

Every result must include an explanation and evidence. A warning sign alone must not automatically label a company or person fraudulent. The engine must not claim that a company is registered, a job is genuine, or a recruiter is affiliated unless the evidence supports that statement.

## 4. Knowledge and capability scope

The model and supporting systems should be developed toward broad competence in:

- General knowledge and everyday fundamentals.
- Mathematics and logical reasoning.
- History, including ancient, medieval, modern and contemporary history.
- Science: physics, chemistry, biology and scientific reasoning.
- Space: astronomy, astrophysics, planetary science, space exploration and cosmology.
- Politics: political systems, institutions, ideologies, history, international relations and current affairs.
- Programming and software engineering: programming languages, algorithms, data structures, debugging, testing, databases, APIs, architecture and repository understanding.
- Technology, computing, networks, hardware, cybersecurity and AI.
- Business, economics and entrepreneurship.
- Indian history, institutions, economy, technology and languages, alongside wider global coverage.

These are target capabilities, not a claim that a 3B model will match much larger state-of-the-art systems in every domain. Each capability must be measured with suitable evaluations.

## 5. Data selection and governance

The user controls what datasets enter Invinox's training corpus.

- Do not discover, download, import, or approve real training datasets without first asking the user what subjects and data types they want.
- Present candidate datasets individually with provider, dataset card, source, licence, terms, languages, subject coverage, size/token estimates, known limitations and relevant risks.
- Keep candidates separate from approved datasets.
- Require explicit user approval before a dataset can enter the training pipeline.
- Record dataset provenance, licence review, approval decision, version and processing history.
- Do not treat recording a licence review as a legal guarantee; assess the actual licence and applicable terms.
- Maintain auditable manifests for raw, cleaned, deduplicated and tokenized data.
- Do not silently change the approved data mix.

The dataset registry and training pipeline must enforce approval status programmatically, not merely rely on a note in documentation.

## 6. System architecture implications

The intended product is a hybrid system:

- **Core model:** Invinox decoder-only Transformer, initially targeted at 3B+ parameters and trained from random initialization.
- **Tokenizer:** Invinox's own tokenizer, versioned with the model.
- **Offline inference:** local quantized model runtime, local configuration and optional local knowledge index.
- **Online research:** search connector/tool layer, source retrieval, content extraction and citation handling.
- **Retrieval:** source-aware indexing over permitted local or cloud documents, with metadata and provenance.
- **Verification engine:** claim decomposition, source comparison, evidence tracking and calibrated outcome labels.
- **Evaluation:** separate suites for language modelling, knowledge, reasoning, coding, retrieval, factuality and scam/job verification.
- **Cloud infrastructure:** Google Cloud for training compute and storage; model releases can be published separately when ready.

The base model's weights do not update automatically when the internet changes. Live information must be obtained through online search/retrieval; offline knowledge must come from model weights and locally available data.

## 7. Evaluation and acceptance criteria

A feature is not complete merely because code runs. It must have repeatable tests.

### Offline mode
- Inference works with network access disabled.
- No outbound network calls are made by the offline path.
- Uncertain answers label estimates and assumptions.
- No fabricated citations or live verification claims appear.

### Online search
- Time-sensitive and changing-fact prompts trigger search.
- Material externally sourced claims include usable citations.
- Source failures and conflicting evidence are disclosed.
- Stable questions do not cause unnecessary search by default.

### Verification
- Tests cover legitimate, fraudulent, suspicious and insufficient-evidence examples.
- Outputs retain source URLs, dates, evidence excerpts or summaries, and limitations.
- The system avoids unsupported accusations.
- Multiple-source corroboration is checked for source independence, not merely duplicate reposts.

### Data governance
- Candidate datasets cannot pass the training gate.
- Only explicitly approved datasets with recorded licence review can enter training.
- Dataset versions and processing manifests are reproducible.

### Model capability
- Track training and validation loss and perplexity.
- Evaluate knowledge, reasoning, history/science, coding and Indian-context coverage separately.
- Use held-out datasets and avoid evaluating only on training data.
- Publish measured results and limitations rather than unsupported capability claims.

## 8. Development order

1. Complete and test the current Transformer and tokenizer prototypes.
2. Finish dataset registry and approval enforcement.
3. Ask the user for desired subject coverage before presenting real dataset candidates.
4. Inspect and approve licensed data; build reproducible preprocessing and tokenization.
5. Implement training, checkpointing, resume, logging and distributed execution on cloud GPUs.
6. Pretrain and evaluate the 3B+ base model.
7. Develop instruction-following, reasoning and coding capabilities with appropriate data and evaluation.
8. Build retrieval and online search with citations.
9. Build the strict claim and internship-verification workflow.
10. Package and test quantized offline inference.
11. Integrate the capabilities into a unified Invinox application with explicit online/offline status.

## 9. User-approved behaviour defaults

| Setting | Required behaviour |
|---|---|
| Online search | Search automatically when information is current, changing, uncertain or requires verification |
| Offline uncertainty | Give the best educated estimate when useful, clearly labelled with confidence/assumptions |
| Verification | Strict evidence-based checks, multiple independent sources where possible |
| Dataset selection | Ask the user what kinds of data they want; require explicit approval for each dataset |

**Current implementation status:** These are approved product requirements. The repository's current prototype does not yet implement online search, offline application mode, the verification engine, or full-scale training.
