# V4 working rules

- Use the Word working plan and decision register in `references/` as the specification. Consult V3 only for an explicitly requested legacy comparison. Do not copy legacy code, datasets, cases or run artifacts into this rebuild.
- Build one box at a time in readable Python modules. Use classes with clear responsibilities and plain functions for pure calculations. Document the reason for evidence, probability and access rules. Test each component offline before committing it.
- Start P1 with Narrative Selection and Task Setup. Select one narrative, preserve its provenance, and give diagnosis and prognosis the same observations in separate contexts. Neither task can read the other's outputs or state. P1 has no historical library, external reference retrieval or web access.
- Keep observations, hypotheses and missing information distinct. Preserve unknown separately from absent. Jev candidate scores and Bayesian numerical estimates have distinct meanings. Keep evidence and number provenance auditable.
- Model selection uses invented scenarios and approved public knowledge questions without real accident cases. The familiar tail strike can illustrate pipeline behavior after specific authorization; it stays out of history, model trials and untouched scoring. Never run paid provider calls without an agreed cap and scope.
- Keep reports, narratives, references, credentials, private run artifacts and evaluation answers outside Git. Stage explicit files and inspect the staged diff before pushing. Make a Git checkpoint after each verified step.

## Build and review checkpoints

Implement P1, then P2, P3, and P4 in the order described in the working plan. Use object-oriented Python for components with state or clear responsibilities. Keep pure calculations in testable functions.

For each box, state its inputs, outputs, and acceptance checks. Implement that box, run its offline tests, and show Kanu the result, any limitations, and the Git status. Stop for Kanu's review before starting the next box. Address requested fixes in the same box and rerun the relevant tests. Keep each verified step in its own commit, then push the reviewed checkpoint to this project's private GitHub repository. Never push another step's unreviewed work with it.
