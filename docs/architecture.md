# Architecture — Saiko Trilingual Machine Translation

## Overview

Saiko is a from-scratch PyTorch Neural Machine Translation (NMT) system supporting:

- Afaan Oromoo (`om`)
- Amharic (`am`)
- English (`en`)

## High-Level Flow

```text
User Input
   ↓
Streamlit UI (frontend/)
   ↓
Multi-Agent Orchestrator (agents/)
   ├── Language Detection Agent (when Auto Detect is used)
   ├── Dictionary Agent (505,653-entry SQLite dictionary)
   ├── Neural Translation Agent (custom PyTorch Seq2Seq fallback)
   └── Quality Agent (confidence + length-ratio checks)
   ↓
Response (translation + confidence + source: dictionary / neural)
