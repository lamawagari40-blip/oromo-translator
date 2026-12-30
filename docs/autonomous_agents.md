# Autonomous / Multi-Agent Layer

The `agents/` package organizes the translation pipeline as a team of specialized agents managed by an orchestrator.

## Agents

- **LanguageDetectionAgent** — detects Oromoo / Amharic / English
- **DictionaryAgent** — canonical dictionary lookup (100% confidence on hit)
- **TranslationAgent** — calls the custom PyTorch model as neural fallback
- **QualityAgent** — validates confidence, length ratio, and emptiness
- **EvaluationAgent** — exact match and length-ratio scoring
- **LanguageTutorAgent** — basic vocabulary/phrase assistance

## Orchestrator

`agents/orchestrator.py` (`TranslationOrchestrator`) runs:

1. Detect language if `auto`
2. Dictionary Agent
3. Translation Agent (neural fallback)
4. Quality Agent

## Package Layout

```text
agents/
├── orchestrator.py
├── config.py
├── core/          # base agent, planner, executor, state
├── specialized/   # domain agents
├── tools/         # thin tool wrappers
├── memory/        # short/long/conversation memory
├── workflows/     # orchestrated workflows
├── prompts/       # prompt templates
└── guardrails/    # permissions + validation
