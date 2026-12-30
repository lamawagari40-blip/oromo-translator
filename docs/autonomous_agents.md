# Multi-Agent / Orchestrated Layer

The `agents/` package organizes Saiko's translation pipeline into modular, specialized agents managed by an orchestrator.

> **Precision note:** This is a modular rule-based + orchestrated multi-agent pipeline (not an LLM autonomous agent system). Each agent has a single responsibility, and `TranslationOrchestrator` routes the request through them in order.

## Execution Flow

```text
User Input (text, src, tgt)
   ↓
TranslationOrchestrator.run()
   ├── 1. LanguageDetectionAgent  (if src == "auto" or None)
   ├── 2. DictionaryAgent         (SQLite 505,653 entries → 100% confidence on hit)
   ├── 3. TranslationAgent        (neural fallback via backend.translate.translate)
   └── 4. QualityAgent            (confidence threshold 50.0, length ratio 0.3–3.0, non-empty)
   ↓
Result dict: {text, confidence, source, ok, reason, src, tgt}
