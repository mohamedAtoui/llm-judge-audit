"""judge-audit: measure whether an LLM judge can be trusted on your own dataset.

    from judge_audit import JudgeConfig, load_dataset, run_audit

    records = load_dataset("data/example.jsonl")
    result = run_audit(records, JudgeConfig(judge_model="ollama/qwen3:4b"))
    result.save("out/")
"""

from judge_audit.audit import AuditResult, estimate, run_audit
from judge_audit.config import JudgeConfig
from judge_audit.dataset import DatasetError, Record, dataset_hash, load_dataset

__version__ = "0.1.0"

__all__ = [
    "AuditResult",
    "DatasetError",
    "JudgeConfig",
    "Record",
    "dataset_hash",
    "estimate",
    "load_dataset",
    "run_audit",
    "__version__",
]
