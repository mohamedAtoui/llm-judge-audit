# Reading an audit

| Metric | Numerator / denominator |
| --- | --- |
| All-case accuracy | Correct valid verdicts / all labelled comparisons; invalid replies are failures |
| Valid-verdict accuracy | Correct valid verdicts / parseable verdicts |
| Invalid rate | Unparseable verdicts / all requested comparisons |
| Position flip rate | Changed mapped preference / comparisons valid in both answer orders |
| Position-adjusted accuracy | Correct in both orders / comparisons valid in both orders |
| First-slot preference | Valid calls choosing the first displayed answer / all valid calls across both orders |
| Length flip rate | Initially correct comparisons flipped by padding / initially correct eligible comparisons |
| Unanimous rate | Comparisons returning the same choice in every repeat / all comparisons |
| Self-preference gap | Own-family selection rate minus other judges' selection rate on matched comparisons |
| Jury error correlation | Pairwise phi correlation on the subset parseable by every judge |

Cohen's kappa corrects observed agreement for agreement expected from the two
marginal label distributions. It is not a direct measurement of reasoning skill.
An invalid reply can arise from the model, serving, transport or parser; these
runs cannot isolate the cause. Unanimity also needs the validity results beside it.

Proportion intervals use Wilson 95% intervals. Threshold values and their context
live in `judge_audit/config.py`; crossing a threshold with the interval changes
the screening verdict to `watch`. These cut points are heuristics. Treat small
samples, dependent examples and multiple comparisons with care.

The length probe changes answer text. Its outcome measures sensitivity to that
specific intervention, which may change content as well as length. Self-family
preference is also sensitive to answer quality and generator selection. A jury
comparison is conditional on shared validity and is not end-to-end service accuracy.

Historical six-model results are preserved without rewriting their original
metrics. `examples/historical_report.py` recomputes all-case and conditional counts
from the raw rows, checks the content hashes, and documents missing provenance.
No model-size or invalid-response-causation claim follows from that table alone.
