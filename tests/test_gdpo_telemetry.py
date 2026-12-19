"""Regression tests for issue #87: GDPO step telemetry extraction from StepLogger."""

from pathlib import Path

from posttrain.metrics import StepLogger, StepRecord


def test_step_logger_as_dicts_and_runner_wiring():
    logger = StepLogger()
    logger.add(StepRecord(method="gdpo", step=1, loss=0.5, reward_mean=0.4, kl_to_sft=0.012))
    logger.add(StepRecord(method="gdpo", step=2, loss=0.3, reward_mean=0.8, kl_to_sft=0.025))
    recs = logger.as_dicts()
    assert len(recs) == 2
    assert recs[-1]["kl_to_sft"] == 0.025
    assert [r["reward_mean"] for r in recs] == [0.4, 0.8]

    for rel in (
        "scripts/posttrain/run_interleaved_varlen_operator_gpu.py",
        "scripts/posttrain/run_multimodal_packed_gpu.py",
    ):
        src = Path(rel).read_text(encoding="utf-8")
        assert "as_dicts" in src
        assert 'gdpo_res["records"]' not in src
        assert ".to_dicts()" not in src
