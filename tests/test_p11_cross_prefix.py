import numpy as np

from scripts.analyze_p11_cross_prefix import CELLS, linear_contrasts
from scripts.run_p11_cross_prefix import (
    checkpoint_paths, diagonal_check, leakage_flags, sample_ids, score_key, score_once,
)


def test_hash_sample_is_nested_order_independent_and_unique():
    candidates = [f"q-{i}" for i in range(800)]
    sample = sample_ids(candidates, 128)
    assert len(set(sample)) == 128
    assert sample == sample_ids(reversed(candidates), 800)[:128]


def test_archived_checkpoints_can_use_a_new_server_root(tmp_path):
    row = {"model": "/original/models/Qwen3.5-9B",
           "checkpoint_adapter": "/original/repo/runs/qwen-grpo/slja/grpo/9b/checkpoint-100"}
    models = tmp_path / "models"
    checkpoints = tmp_path / "experiment"
    model, adapter = checkpoint_paths(row, models, checkpoints)
    assert model == str(models / "Qwen3.5-9B")
    assert adapter == str(checkpoints / "runs/qwen-grpo/slja/grpo/9b/checkpoint-100")
    assert checkpoint_paths(dict(row, checkpoint_adapter=None), models, checkpoints)[1] is None


def test_historical_question_table_accepts_tracked_p08_schema(tmp_path):
    from scripts.analyze_p11_cross_prefix import historical_questions

    path = tmp_path / "history.csv"
    path.write_text("question_id,anchored_strict_initial_correct,correct\nq1,1,0\n")
    table, source = historical_questions(path)
    assert source == path
    assert table[["I", "F"]].iloc[0].tolist() == [1, 0]


def test_answer_flag_preserves_mentions_as_separate_signal():
    result = leakage_flags("[规范匹配] yes: 排除选项 A，正确答案为 B。", ["A", "B"], "B", "B")
    assert result["mentioned_labels"] == ["A", "B"]
    assert result["answer_cue_labels"] == ["B"]
    assert result["explicit_gold_cue"] and result["explicit_strict_label_cue"]


def test_only_blocked_arms_share_scores_across_different_text():
    a = score_key([11,12], [20,21], 1, [30], True)
    b = score_key([11,12], [22,23], 1, [30], True)
    assert a == b == ((11,12,0,30),(2,3,"replay"))
    assert score_key([11,12], [20,21], 1, [30], False) != score_key([11,12], [22,23], 1, [30], False)
    assert a != score_key([11,12], [20,21], 1, [31], True)


def test_scores_are_cached_within_a_question():
    class Adapter:
        calls = 0
        def _candidate_scores(self, context, candidates, length_norm, block):
            self.calls += 1
            assert not length_norm and block == (2,3,"replay")
            return [float(x) for x in context]
    adapter, cache = Adapter(), {}
    key = score_key([11,12], [20,21], 1, [30], True)
    assert score_once(adapter,cache,key,[[40],[41]]) == score_once(adapter,cache,key,[[40],[41]])
    assert adapter.calls == 1


def test_diagonal_audit_detects_probability_and_grid_drift():
    first = {"t": 0, "p_full": [.6, .4], "p_blocked": [.6, .4], "d": 0.}
    last = {"t": 10, "p_full": [.8, .2], "p_blocked": [.7, .3], "d": .1}
    observed = {"curve": [first, last], "ccr_mean": .05}
    assert diagonal_check(observed, [first, last])["status"] == "within_tolerance"
    assert diagonal_check(observed, [first, dict(last, t=9)])["status"] == "offset_mismatch"
    assert diagonal_check(observed, [first, dict(last, p_full=[.76, .24])])["status"] == "out_of_tolerance"


def test_symmetrized_differences_sum_to_the_diagonal_and_interaction_cancels_additive_terms():
    effects = linear_contrasts()
    a = dict(zip(CELLS, np.array([1,3,2,4,6,5,9,11,10],float)))
    b = a.copy()
    b["sft","sft"] += 2
    def estimate(matrix,name):
        return sum(matrix[k]*v for k,v in effects[name].items())
    assert estimate(a,"interaction") == 0.
    assert estimate(b,"interaction") == 2.
    assert estimate(b,"diagonal") == estimate(b,"receiver_avg_sg") + estimate(b,"source_avg_sg")


def test_summary_reports_matched_64_subset_and_paired_interaction():
    import pandas as pd
    from scripts.analyze_p11_cross_prefix import export_tables

    rows, base = [], []
    for i in range(6):
        tag = dict(dataset="lexeval", model_size="4b", question_id=str(i), case_id=str(i))
        base.append(dict(**tag, method="base", I=1, anchored_strict_eci=1, anchored_strict_group="Q4"))
        for regime in ("full", "first64", "answer_anchor"):
            for s, r in CELLS:
                if i == 0 and regime == "first64":
                    rows.append(dict(**tag, regime=regime, source=s, receiver=r,
                                     status="first64_common_ineligible"))
                    continue
                value = (.05 if s == "sft" else 0) + (.10 if r == "sft" else 0)
                if s == r == "sft":
                    value += .02
                rows.append(dict(**tag, regime=regime, source=s, receiver=r, status="ok",
                                 ccr_mean=value, start_label="A"))
    tables = export_tables(pd.DataFrame(rows),pd.DataFrame(rows),pd.DataFrame(base),6)
    interaction = tables["effects"].query("regime=='full' and contrast=='interaction' and scope=='all' and support=='all_nine'")
    assert np.isclose(interaction.iloc[0].estimate,.02)
    paired = tables["sensitivity"].query("regime=='first64' and contrast=='interaction'")
    assert paired.iloc[0].n == 5
    assert np.isclose(paired.iloc[0].alternate_minus_full,0.)
