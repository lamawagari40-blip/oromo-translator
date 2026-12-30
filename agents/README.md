# agents/ — Multi-Agent Translation Layer

Modular multi-agent pipeline for the Saiko trilingual translator
(Afaan Oromoo ↔ Amharic ↔ English).

## Architecture

```text
agents/
├── orchestrator.py        # main entry point (coordinates all agents)
├── config.py              # thresholds and settings
├── core/                  # base classes: agent, state, planner, executor
├── specialized/           # domain agents: detection, dictionary, translation, quality, evaluation, tutor
├── tools/                 # thin tool wrappers around specialized agents
├── memory/                # short-term, long-term, and conversation memory
├── workflows/             # orchestrated workflows for translation, quality, tutor
├── prompts/               # system and agent prompt templates
└── guardrails/            # permissions and output validation
