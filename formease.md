# FormEase AI

**An Intelligent Form Filling and Guidance System**

FormEase AI is a hybrid intelligence engine that fills out and guides users through complex forms by combining two independent inference paths — a deterministic parametric search and a pattern-based associative recall model — and reconciling them through a self-adjusting weighted ensemble that gets smarter with every run.

---

## Table of Contents

- [Concept](#concept)
- [Architecture](#architecture)
  - [Path A — Standard Parametric Search](#path-a--standard-parametric-search)
  - [Path B — Sparse Distributed Memory (Associative Pattern Recall)](#path-b--sparse-distributed-memory-associative-pattern-recall)
  - [The Adaptive Weighting Layer](#the-adaptive-weighting-layer)
- [File Structure](#file-structure)
- [Data Flow](#data-flow)
- [Design Principles & Anti-Patterns Avoided](#design-principles--anti-patterns-avoided)
- [Modern SWE Practices](#modern-swe-practices)
- [Getting Started](#getting-started)
- [Roadmap](#roadmap)

---

## Concept

Most form-filling tools rely on a single strategy: rigid field-matching rules, or a black-box ML model. Both fail in different ways — rules break on novel layouts, models hallucinate on rare fields. FormEase AI runs **two independent, structurally different reasoning paths in parallel** on every form, then lets a lightweight meta-learner decide, per field and over time, which path to trust and by how much.

The system never "chooses" one path permanently. It keeps both alive forever and continuously re-weights them, which means it doesn't rot when form layouts, terminology, or user behavior drift — it adapts.

---

## Architecture

```
                    ┌────────────────────┐
                    │     Input Form      │
                    │ (HTML/PDF/Image/DOM)│
                    └─────────┬───────────┘
                              │
              ┌───────────────┴────────────────┐
              ▼                                 ▼
  ┌───────────────────────┐        ┌────────────────────────────┐
  │   PATH A               │        │   PATH B                     │
  │   Standard Parametric  │        │   Sparse Distributed Memory  │
  │   Search Engine        │        │   Associative Recall         │
  └───────────┬────────────┘        └──────────────┬───────────────┘
              │  field:value + confidence            │ field:value + confidence
              ▼                                       ▼
              └────────────────┬──────────────────────┘
                                ▼
                    ┌────────────────────────┐
                    │  Adaptive Weighting /    │
                    │  Self-Feeding Ensemble   │
                    └───────────┬───────────────┘
                                ▼
                    ┌────────────────────────┐
                    │  Final Field Predictions │
                    │  + Guidance Prompts       │
                    └───────────┬───────────────┘
                                ▼
                    ┌────────────────────────┐
                    │  Outcome Feedback Loop   │
                    │  (accuracy → new weights)│
                    └────────────────────────┘
```

### Path A — Standard Parametric Search

The deterministic, explainable backbone. Given a form, it:

1. Extracts field metadata (labels, `name`/`id` attributes, placeholder text, ARIA hints, nearby DOM text).
2. Normalizes tokens (casing, stemming, synonym expansion via a static thesaurus).
3. Matches against a **known schema library** (name, address, DOB, SSN-pattern, email, phone, etc.) using weighted string similarity (Levenshtein / Jaro-Winkler) and regex validators.
4. Ranks candidate field mappings by parametric confidence score.

This path is fast, fully explainable, and deterministic — same input always yields the same output. It is the system's "ground truth when confident" path.

**Strengths:** predictable, auditable, cheap, no training required.
**Weaknesses:** brittle on novel phrasing, unlabeled fields, or unconventional layouts.

### Path B — Sparse Distributed Memory (Associative Pattern Recall)

The obscure-but-powerful path, based on **Kanerva's Sparse Distributed Memory (SDM)** — an associative memory model from the theoretical neuroscience/ML literature (not a mainstream deep learning approach). Instead of classifying fields directly, it:

1. Encodes each field's surrounding context (visual position, DOM depth, sibling elements, historical fill patterns) into a high-dimensional binary/bipolar vector.
2. Stores past successful (context-vector → field-type) associations in a sparse, content-addressable memory space rather than a dense trained model.
3. On a new form, queries the memory by **similarity within a Hamming-distance radius** rather than nearest-neighbor-only matching — allowing "fuzzy resonance" across many weakly-similar past examples simultaneously, which is what gives it robustness to layout drift that embedding-based lookalikes tend to miss.
4. Returns a probabilistic field-type distribution rather than a single label.

This path shines exactly where Path A fails: forms with ambiguous, missing, or misleading labels, where the *pattern of the form's structure* is a better signal than its literal text.

**Strengths:** robust to novel/obscure layouts, improves with more data, tolerant of noisy input.
**Weaknesses:** less explainable, needs a warm memory to be useful, more compute per query.

### The Adaptive Weighting Layer

The self-feeding algorithm that ties both paths together:

1. **Per-field weighting** — each field type carries its own `(w_A, w_B)` weight pair rather than one global weight, since Path A might dominate on `email` while Path B dominates on oddly-labeled custom fields.
2. **Blended confidence** — final prediction = `w_A * confidence_A + w_B * confidence_B`, normalized, with disagreement between paths flagged for human-in-the-loop confirmation rather than silently guessed.
3. **Feedback ingestion** — after a form is submitted (or corrected by the user), the actual outcome is logged as ground truth.
4. **Weight update rule** — a bounded, decayed update (conceptually similar to a multiplicative-weights / exponential-moving-average scheme) nudges `w_A`/`w_B` toward whichever path was more accurate for that field type, with a decay factor so old evidence doesn't dominate forever.
5. **Guardrails** — weights are clipped to a sane range (never fully zeroing out a path) so the system can always recover if one path temporarily degrades, and updates are batched/reviewed rather than applied on a single noisy sample.

Every completed run is a training signal. The more forms FormEase AI processes, the sharper its per-field trust calibration becomes — hence "self-feeding."

---

## File Structure

```
formease-ai/
├── README.md
├── pyproject.toml               # or package.json, depending on stack
├── .env.example
├── .pre-commit-config.yaml
├── docs/
│   ├── architecture.md
│   ├── sdm-model-notes.md       # design notes on the associative memory path
│   └── adr/                     # architecture decision records
│       └── 0001-dual-path-ensemble.md
├── src/
│   └── formease/
│       ├── __init__.py
│       ├── config.py             # typed settings, env-driven
│       ├── ingestion/
│       │   ├── form_parser.py    # HTML/PDF/DOM/image → normalized form schema
│       │   └── field_extractor.py
│       ├── path_a_parametric/
│       │   ├── schema_library.py
│       │   ├── normalizer.py
│       │   ├── matcher.py        # string similarity + regex validators
│       │   └── scorer.py
│       ├── path_b_sdm/
│       │   ├── encoder.py        # context → high-dim vector
│       │   ├── memory_store.py   # sparse distributed memory implementation
│       │   ├── retriever.py      # Hamming-radius associative query
│       │   └── scorer.py
│       ├── ensemble/
│       │   ├── weighting.py      # per-field weight table
│       │   ├── blender.py        # combines path outputs
│       │   └── feedback_loop.py  # accuracy tracking + weight updates
│       ├── guidance/
│       │   ├── prompt_generator.py   # user-facing hints/explanations
│       │   └── conflict_resolver.py  # human-in-the-loop escalation
│       ├── storage/
│       │   ├── models.py
│       │   ├── repository.py
│       │   └── migrations/
│       └── api/
│           ├── routes.py
│           └── schemas.py
├── tests/
│   ├── unit/
│   │   ├── test_path_a.py
│   │   ├── test_path_b.py
│   │   └── test_ensemble.py
│   ├── integration/
│   │   └── test_end_to_end_form_fill.py
│   └── fixtures/
│       └── sample_forms/
├── scripts/
│   ├── seed_memory.py            # warm up Path B's SDM store
│   └── replay_feedback.py        # offline weight recalibration
└── .github/
    └── workflows/
        ├── ci.yml
        └── lint.yml
```

---

## Data Flow

1. **Ingest** — form is parsed into a normalized schema (fields, positions, context).
2. **Dual inference** — Path A and Path B run independently and in parallel (no shared state at inference time, to keep them decoupled and independently testable).
3. **Blend** — the ensemble layer combines both outputs per field using current weights.
4. **Guide/Fill** — high-confidence fields are auto-filled; low-confidence or conflicting fields trigger a guidance prompt to the user.
5. **Learn** — the real outcome (user acceptance, correction, or rejection) is logged and fed back into both the SDM memory store and the ensemble's weight table.

---

## Design Principles & Anti-Patterns Avoided

- **No god object** — ingestion, inference, ensembling, and guidance are separate modules with narrow interfaces; no single class owns the whole pipeline.
- **No silent fallback** — if both paths disagree and confidence is low, the system escalates to the user rather than guessing and hiding the uncertainty.
- **No global mutable weight state** — weights are versioned and updated through an explicit, auditable feedback loop, not mutated in place from arbitrary call sites.
- **No premature ML lock-in** — Path A remains fully rule-based and independently useful even if Path B or the ensemble layer is disabled, avoiding a hard dependency on a "magic model."
- **No unbounded memory growth** — the SDM store uses decay/pruning rather than growing forever, avoiding the classic "cache that never evicts" problem.
- **No leaky abstractions between paths** — Path A and Path B never call into each other directly; they only communicate through the ensemble layer's typed interface.
- **No single-sample weight updates** — avoids thrashing/overfitting to one noisy outcome by batching and bounding weight adjustments.

## Modern SWE Practices

- **Typed interfaces** throughout (type hints / static typing) with schema validation at every module boundary.
- **Dependency injection** for storage, config, and the memory store so components are independently testable and mockable.
- **CI/CD** with lint, type-check, and test gates on every PR (`.github/workflows/`).
- **Pre-commit hooks** for formatting and static analysis.
- **Architecture Decision Records (ADRs)** to document why the dual-path design was chosen over alternatives.
- **Observability** — structured logging and metrics on path agreement rate, weight drift, and per-field accuracy over time, not just aggregate accuracy.
- **Feature-flagged rollout** — the ensemble's weighting behavior can be toggled/pinned per environment for safe experimentation.
- **Test pyramid** — heavy unit coverage on each path in isolation, integration tests on the full pipeline, and replayable fixtures for regression testing the ensemble's learning behavior.

---

## Getting Started

```bash
git clone <repo-url>
cd formease-ai
# install deps per your chosen stack (pyproject.toml / package.json)
cp .env.example .env
# run the seed script to warm Path B's associative memory
python scripts/seed_memory.py
```

---

## Roadmap

- [ ] Confidence calibration dashboard (per-field weight visualization over time)
- [ ] Pluggable schema library for domain-specific forms (legal, medical, government)
- [ ] Active learning loop — surface the most "informative" low-confidence fields for human labeling first
- [ ] Explainability layer for Path B (surface which past examples drove a given match)
