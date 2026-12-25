# Architecture — YouTube Productivity Intelligence System

## Overview

The system is structured into four independent local layers, plus a clean versioned JSON contract (`v1`) for integration with any external desktop productivity application.

```mermaid
flowchart LR
    EXT["Chrome Extension (MV3)<br/>SPA nav + playback delta"] -->|"POST /api/v1/youtube/classify"| API["Local FastAPI Backend<br/>127.0.0.1:8000"]
    API --> GEN["General Content Model<br/>3-Class TF-IDF + Calibrated LinearSVC"]
    API --> POL["Personal Policy Engine<br/>Rules + Binary Personal Model"]
    API --> STORE["Append-Only JSONL Store<br/>predictions / events / feedback / unverified"]
    STORE --> RETRAIN["Controlled Retraining Pipeline<br/>Gate + Version Archive + Rollback"]
    RETRAIN --> POL
    API --> DASH["Local Analytics Dashboard"]
    API -.->|"Shared JSON Contract v1"| APP["External Productivity App<br/>EnsembleProductivityAuditor"]
```

## Non-Negotiable Boundaries

1. **Local-first privacy:** Monitoring, prediction logs, and personal feedback remain on the local PC by default. No screen recording, no keystrokes, no unrelated browsing.
2. **Separation of concerns:**
   - **Content classification** (objective 3-class: technical education / other educational / entertainment).
   - **Personal productivity** (subjective binary: productive / unproductive / uncertain pending user feedback).
3. **Training hygiene:** Unverified model predictions are logged separately and **never** promoted into ground-truth training data.
4. **Immutable dataset & model lineage:** `data/original/` is never overwritten; models are versioned under `backend/models/{general,personal}/` with `active.json` pointers for safe rollback.
