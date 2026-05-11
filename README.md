# Context-Sensitive Value Mapping

Code reference for the Bachelor thesis:

> **Prototypische Entwicklung einer zweistufigen Pipeline für kontextsensitives Wertemapping mit Kandidatengenerierung und ML-basiertem Re-Ranking**

Frank Schneider · DHBW Stuttgart · 2026

## Overview

This repository contains the source code of the prototype developed as part of the Bachelor thesis. The structure follows the conceptual building blocks of the thesis, grouping files by their role in the overall system: suggestion pipeline, expert interaction, and cross-cutting infrastructure.

## Repository Structure

```text
.
├── suggestion-pipeline/
│   ├── scope-selection/
│   │   ├── scope_recommendation.py
│   │   ├── scope_recommender_router.py
│   │   └── scope_recommender_service.py
│   ├── mapping-type-recommendation/
│   │   └── type_recommendation.py
│   ├── candidate-generation/
│   │   ├── candidate_filtering.py
│   │   └── feature_engineering.py
│   ├── reranking/
│   │   ├── convert_model.py
│   │   └── model_service.py
│   └── explanations/
│       └── recommendation_explanation.py
├── expert-interaction/
│   ├── ui/
│   │   ├── FeedbackHistory.tsx
│   │   ├── frontend_api_client.ts
│   │   ├── frontend_envs.js
│   │   ├── mapping.api.ts
│   │   ├── MappingPage.tsx
│   │   ├── MappingResults.tsx
│   │   ├── mappingSlice.ts
│   │   ├── mtMatching.api.ts
│   │   ├── MTMatchingPage.tsx
│   │   ├── mtMatchingSlice.ts
│   │   ├── RecommendationResults.tsx
│   │   ├── ScopeSelector.tsx
│   │   └── SuggestionsTable.tsx
│   └── feedback/
│       ├── feedback_router.py
│       ├── feedback_service.py
│       ├── mt_feedback_router.py
│       └── mt_feedback_service.py
├── infrastructure/
│   ├── orchestration/
│   │   ├── fastapi_lifecycle.py
│   │   ├── suggestion_orchestration.py
│   │   └── suggestions_router.py
│   └── runtime/
│       ├── embedding_service.py
│       ├── fabric_client.py
│       ├── overview_catalog_service.py
│       ├── schemas.py
│       └── settings.py
├── training-notebooks/
│   ├── value_mapping_feature_engineering.ipynb
│   ├── value_mapping_training.ipynb
│   ├── scope_selection_feature_engineering.ipynb
│   ├── scope_selection_training.ipynb
│   ├── baseline_comparison.ipynb
│   └── README.md
├── environment/
│   ├── package.json
│   └── pyproject.toml
├── .env_template
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
└── SOURCES.txt
```

## Modules

### Suggestion Pipeline

The core ML-driven pipeline that generates mapping suggestions, corresponding to Chapter 4 of the thesis.

| Module | Description |
| --- | --- |
| `suggestion-pipeline/scope-selection/` | Selection of relevant source columns and scope candidates (Sec. 4.2) |
| `suggestion-pipeline/mapping-type-recommendation/` | Decision between Mapping Table, Derivation, and Defined Value |
| `suggestion-pipeline/candidate-generation/` | Candidate space reduction and feature engineering (Sec. 4.3) |
| `suggestion-pipeline/reranking/` | GBT inference, scoring, and ranking of target value candidates (Sec. 4.3) |
| `suggestion-pipeline/explanations/` | Human-readable explanation texts with deterministic fallback |

### Expert Interaction

The human-in-the-loop layer: the web-based interface experts use to review suggestions, and the feedback mechanisms that capture their decisions.

| Module | Description |
| --- | --- |
| `expert-interaction/ui/` | React page components, result views, API clients, Redux state, and configuration |
| `expert-interaction/feedback/` | Feedback capture and persistence for value mapping and mapping-table feedback |

### Infrastructure

Cross-cutting services shared across the pipeline and the interaction layer.

| Module | Description |
| --- | --- |
| `infrastructure/orchestration/` | FastAPI application entry point and suggestion request orchestration |
| `infrastructure/runtime/` | Fabric client, embedding service, SQL endpoint integration, schemas, and settings |

### Training Notebooks

| Module | Description |
| --- | --- |
| `training-notebooks/` | Sanitized Microsoft Fabric notebook snapshots for feature engineering, model training, and baseline comparison (see [training-notebooks/README.md](training-notebooks/README.md)) |

### Other

| File / Folder | Description |
| --- | --- |
| `environment/` | Trimmed dependency references for the Python service (`pyproject.toml`) and the React application (`package.json`) |
| `.env_template` | Required environment variables with placeholder values |
| `requirements.txt` | Flat Python dependency list |

## Not Included

- Raw data, exported tables, and trained model artefacts
- Credentials, service principal values, API keys, tokens, or real endpoints
- Deployment templates, container images, build output, and local caches

## Reproducibility

The prototype requires Microsoft Fabric, Lakehouse tables, MLflow model artefacts, and an OpenAI-compatible runtime service. These resources are environment-specific and are not included. The files in this repository make the implementation logic auditable but do not replace a production runtime environment.

Key configuration variables are documented in `.env_template`. Python and frontend dependencies are listed in `requirements.txt` and `environment/`.

## Academic Use Notice

> This repository is part of an academic research project submitted as a Bachelor's thesis at DHBW Stuttgart. All external resources are used strictly for academic and non-commercial purposes.
