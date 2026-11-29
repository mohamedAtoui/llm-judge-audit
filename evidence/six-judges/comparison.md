# Six-judge comparison

Historical runs on the same 150 frozen JudgeBench pairs, temperature 0, seed 0.
Every cell is recomputed from saved verdict rows; no model calls are made.

| judge | correct / all | correct / valid | invalid / all | flips / comparable | correct both / all | correct both / comparable |
| --- | --- | --- | --- | --- | --- | --- |
| qwen4b | 85/150 (56.7%) | 85/143 (59.4%) | 7/150 (4.7%) | 69/142 (48.6%) | 54/150 (36.0%) | 54/142 (38.0%) |
| qwen14b | 116/150 (77.3%) | 116/149 (77.9%) | 1/150 (0.7%) | 32/148 (21.6%) | 102/150 (68.0%) | 102/148 (68.9%) |
| qwen32b | 115/150 (76.7%) | 115/147 (78.2%) | 3/150 (2.0%) | 30/146 (20.5%) | 98/150 (65.3%) | 98/146 (67.1%) |
| phi4 | 80/150 (53.3%) | 80/147 (54.4%) | 3/150 (2.0%) | 66/144 (45.8%) | 39/150 (26.0%) | 39/144 (27.1%) |
| ministral8b | 91/150 (60.7%) | 91/150 (60.7%) | 0/150 (0.0%) | 127/150 (84.7%) | 18/150 (12.0%) | 18/150 (12.0%) |
| gptoss20b | 101/150 (67.3%) | 101/133 (75.9%) | 17/150 (11.3%) | 16/120 (13.3%) | 89/150 (59.3%) | 89/120 (74.2%) |

## Provenance and limits

- Raw responses, parsed verdicts, prompts and original configurations are in the six compressed JSON artifacts.
- `manifest.json` records checksums, exact example IDs, model IDs and the original artifact checksums.
- Historical model commits and the upstream dataset revision were not recorded. Their values remain null; the content snapshot is frozen here.
- These runs test baseline and answer-order sensitivity only. They do not identify the cause of invalid responses or establish model-size effects.
- Conditional columns exclude invalid responses. All-case columns count them as failures. The denominators differ and must not be compared as equivalent.
- The sample is small and not representative of every judge task. No prompt ablation has been run for this comparison.

Data: [ScalerLab/JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench), MIT; [JudgeBench paper](https://arxiv.org/abs/2410.12784).
