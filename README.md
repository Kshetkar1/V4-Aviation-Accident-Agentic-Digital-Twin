# V4 Aviation Accident Agentic Digital Twin

A Python research rebuild for aviation accident diagnosis, prognosis, and investigation decision support. The system is designed to rank possible causes and estimate sequences and outcomes from supplied observations. Its predictive accuracy and usefulness require independent evaluation.

## Build order

1. **P1** — Prepare the current narrative and create independent diagnosis and prognosis contexts. Build routing, specialist analysis, scoring, inference and review one component at a time. P1 uses pretrained model knowledge and designated starting probability tables with external retrieval disabled.
2. **P2** — Prepare versioned evidence and reference labels. Record their source and keep evaluation answers out of analysis inputs.
3. **P3** — Admit eligible historical reports, build a traceable table update, and compare matched cases with web off. Test screened web access as a separate condition.
4. **P4** — Compare follow-up investigation options with explicit assumptions about costs, missed findings and coverage.

The initial commit sets up the repository. The first implementation milestone is P1 Box 1. Use regular Python modules for the implementation and add a notebook later if it helps demonstrate the submitted code.

## Working references

The local `references/` directory holds the current Word working plan and the decision register. Read the current rebuild flow in the plan. The earlier architecture drawings document the original implementation.

Work one box at a time. Write its acceptance check, test it offline, inspect the output and commit the verified change. Use invented cases or approved non-case knowledge benchmarks for model selection. Keep real data, private artifacts and credentials outside Git.
