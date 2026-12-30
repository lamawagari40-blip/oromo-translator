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
   ├── Language Detection
   ├── Dictionary Lookup (42,739 canonical entries)
   ├── Neural Fallback (custom PyTorch Seq2Seq)
   └── Quality Check
   ↓
Response (translation + confidence + source)
