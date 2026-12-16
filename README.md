# V4 Aviation Accident Agentic Digital Twin

A Python research rebuild for aviation accident diagnosis, prognosis, and investigation decision support. The system is designed to rank possible causes and estimate sequences and outcomes from supplied observations. Its predictive accuracy and usefulness require independent evaluation.

## Build order

1. **P1**. Prepare the current narrative and create independent diagnosis and prognosis contexts. Build routing, specialist analysis, scoring, inference and review one component at a time. P1 uses pretrained model knowledge and designated starting probability tables with external retrieval disabled.
2. **P2**. Prepare versioned evidence and reference labels. Record their source and keep evaluation answers out of analysis inputs.
3. **P3**. Admit eligible historical reports, build a traceable table update, and compare matched cases with web off. Test screened web access as a separate condition.
4. **P4**. Compare follow-up investigation options with explicit assumptions about costs, missed findings and coverage.

P1 starts with **Narrative Selection and Task Setup**, then **Anomaly Selection and Specialist Routing**. Both stages have offline tests. Live model sessions still need verification. Use regular Python modules for the implementation and add a notebook later if it helps demonstrate the submitted code.

## Working references

The local `references/` directory holds the current Word working plan and the decision register. Read the current rebuild flow in the plan. The earlier architecture drawings document the original implementation.

Work one box at a time. Write its acceptance check, test it offline, inspect the output and commit the verified change. Use invented cases or approved non-case knowledge benchmarks for model selection. Keep real data, private artifacts and credentials outside Git.


## Narrative Selection and Task Setup

This stage takes one aircraft record and prepares the same selected input for two independent tasks. The entry point is `RunController.prepare(record)` in [narrative_setup.py](aviation_twin/narrative_setup.py).

| Component | Responsibility |
| --- | --- |
| `RecordProvenance` and `NarrativeRecord` | Store the event, aircraft, source version and two narrative fields for a single record. |
| `NarrativeSelector.select` | Choose the full preliminary narrative first, fall back to the final narrative on the same record, or return an exclusion. |
| `SelectedNarrative` and `NarrativeExclusion` | Preserve the selected field and original text, or record why the record could not be used. |
| `RunController.prepare` | Select once and make two contexts with different run IDs. |
| `TaskContext` and `PreparedP1Run` | Carry the shared immutable input and the separate diagnosis and prognosis identities, with retrieval disabled. |

The input record accepts `narr_accp` and `narr_accf`. Keep `narr_cause`, the NTSB probable-cause narrative, out of both analysis contexts. The evaluator can use it to check diagnosis after the prediction is saved. A selected narrative can still describe later findings or outcomes, so the contexts are marked retrospective.

## Anomaly Selection and Specialist Routing

This stage takes one prepared task context, checks the selected anomaly and phase against the narrative, generates the task question, and sends it to Sol and Opus for specialist selection. The entry point is `RoutingWorkflow.run(context)` in [routing_workflow.py](aviation_twin/routing_workflow.py).

| Component | Responsibility |
| --- | --- |
| `TaskQuestionPreparer.prepare` | Check cited passages, generate the diagnosis or prognosis question, and return an explicit failure if the anomaly remains unresolved. |
| `DualRouter.route` | Validate the two decisions and merge the specialist choices, including General. |
| `RoutingResultStore.save` | Save the original decisions, merged list, and any failures in a private record for that run. |

Run the offline checks with `python3 -m unittest discover -s tests -v`. The tests use invented narratives and simulated model replies.
