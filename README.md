# V4 Aviation Accident Agentic Digital Twin

A Python research rebuild for aviation accident diagnosis, prognosis, and investigation decision support. The system is designed to rank possible causes and estimate sequences and outcomes from supplied observations. Its predictive accuracy and usefulness require independent evaluation.

## Build order

1. **P1**. Prepare the current narrative and create independent diagnosis and prognosis contexts. Build routing, specialist analysis, scoring, inference and review one component at a time. P1 uses pretrained model knowledge and designated starting probability tables with external retrieval disabled.
2. **P2**. Prepare versioned evidence and reference labels. Record their source and keep evaluation answers out of analysis inputs.
3. **P3**. Admit eligible historical reports, build a traceable table update, and compare matched cases with web off. Test screened web access as a separate condition.
4. **P4**. Compare follow-up investigation options with explicit assumptions about costs, missed findings and coverage.

The current checkpoint is P1 Box 1. It selects the narrative and prepares the two task contexts. Use regular Python modules for the implementation and add a notebook later if it helps demonstrate the submitted code.

## Working references

The local `references/` directory holds the current Word working plan and the decision register. Read the current rebuild flow in the plan. The earlier architecture drawings document the original implementation.

Work one box at a time. Write its acceptance check, test it offline, inspect the output and commit the verified change. Use invented cases or approved non-case knowledge benchmarks for model selection. Keep real data, private artifacts and credentials outside Git.


## P1 Box 1 walkthrough

The goal is to take one aircraft record and prepare the same selected input for two independent tasks.

| Component | Responsibility |
| --- | --- |
| `RecordProvenance` and `NarrativeRecord` | Store the event, aircraft, source version and two narrative fields for a single record. |
| `NarrativeSelector.select` | Choose the full preliminary narrative first, fall back to the final narrative on the same record, or return an exclusion. |
| `SelectedNarrative` and `NarrativeExclusion` | Preserve the selected field and original text, or record why the record could not be used. |
| `RunController.prepare` | Select once and make two contexts with different run IDs. |
| `TaskContext` and `PreparedP1Run` | Carry the shared immutable input and the separate diagnosis and prognosis identities, with retrieval disabled. |

Box 1 accepts `narr_accp` and `narr_accf`. Keep `narr_cause`, the NTSB probable-cause narrative, out of both analysis contexts. The evaluator can use it to check diagnosis after the prediction is saved. A selected narrative can still describe later findings or outcomes, so the contexts are marked retrospective.

Run the offline checks with `python3 -m unittest discover -s tests -v`. The invented cases cover field priority, blank and null exports, exclusion, provenance, separate run identities and retrieval settings. Provider request isolation is checked when the pipeline reaches provider wiring.
