# V4 working rules

- Use the Word working plan and decision register in `references/` as the specification. Consult V3 only for an explicitly requested legacy comparison. Do not copy legacy code, datasets, cases or run artifacts into this rebuild.
- Build one box at a time in readable Python modules. Use classes with clear responsibilities and plain functions for pure calculations. Document the reason for evidence, probability and access rules. Test each component offline before committing it.
- Start at P1 Box 1. Select one narrative, preserve its provenance, and give diagnosis and prognosis the same observations in separate contexts. Neither task can read the other's outputs or state. P1 has no historical library, external reference retrieval or web access.
- Keep observations, hypotheses and missing information distinct. Preserve unknown separately from absent. Jev candidate scores and Bayesian numerical estimates have distinct meanings. Keep evidence and number provenance auditable.
- Model selection uses invented scenarios and approved public knowledge questions without real accident cases. The familiar tail strike can illustrate pipeline behavior after specific authorization; it stays out of history, model trials and untouched scoring. Never run paid provider calls without an agreed cap and scope.
- Keep reports, narratives, references, credentials, private run artifacts and evaluation answers outside Git. Stage explicit files and inspect the staged diff before pushing. Make a Git checkpoint after each verified step.
