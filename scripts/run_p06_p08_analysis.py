"""Analyze the frozen P0 question table and archived curves on CPU."""

import argparse
import json
import os
from collections import defaultdict
from itertools import product
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from scripts.run_research_p0 import CaseBootstrap, SEED, THRESHOLDS, read_thresholds
from scripts.section3_offline_data import ARCHIVE, ROOT, STAGES, jsonl, original_rollout

P0 = ROOT / "runs/research-p0"
PROTOCOLS = ("anchored_strict", "anchored_end", "original_strict")
MAIN = PROTOCOLS[0]
QUADRANTS = ("Q1", "Q2", "Q3", "Q4", "Missing")
GROUP_NAMES = dict(zip(("eci0_high", "eci1_high", "eci0_low", "eci1_low", "missing"), QUADRANTS))
METHODS = ("sft", "grpo", "dpo")
CHECKPOINTS = (25, 50, 100)
INTERVALS = ((0, 25), (0, 50), (0, 100), (25, 50), (50, 100))
PAIRS = (("sft", "grpo"), ("sft", "dpo"), ("dpo", "grpo"))
GROUP_PAIRS = (("Q1", "Q2"), ("Q1", "Q3"), ("Q2", "Q4"), ("Q3", "Q4"))
STATES = ("correct", "legal_wrong", "invalid")
METRICS = ("ccr_auc", "ccr_mean", "endpoint_kl", "reasoning_tokens")
SIGNED = ("delta_gold_mean", "delta_gold_end")
CURVE_CUTS = (32, 64, 96)
REPS = 5000
MIN_CASES = 5


def divide(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def sampled_ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator > 0)


def summarize(draws, name):
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [.025, .975]) if len(draws) else (np.nan, np.nan)
    return {f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_bootstrap_n": len(draws)}


def n_cases(boot, mask):
    return len(np.unique(boot.index[mask]))


def cohort(boot, mask, eligible=None):
    denominator = len(mask) if eligible is None else int(eligible.sum())
    n = int(mask.sum())
    return dict(n=n, n_cases=n_cases(boot, mask), eligible_n=denominator, coverage=divide(n, denominator))


def ratio(boot, values, mask, denominator=None):
    """Ratio of sums, drawing cases from the entire configuration every time."""
    denominator = mask if denominator is None else denominator
    point = divide(values[mask].sum(), denominator.sum())
    draws = np.full(REPS, np.nan)
    if n_cases(boot, mask) >= MIN_CASES:
        included = np.bincount(boot.index[denominator], minlength=boot.count)
        sums = np.bincount(boot.index[mask], weights=values[mask].astype(float), minlength=boot.count)
        nonzero = (included != 0) | (sums != 0)
        if nonzero.sum() < boot.count / 4:
            total = boot.weights[:, nonzero] @ np.column_stack((sums[nonzero], included[nonzero]))
        else:
            total = boot.weights @ np.column_stack((sums, included))
        draws = sampled_ratio(total[:, 0], total[:, 1])
    return point, draws


def estimate(boot, name, values, mask, denominator=None):
    point, draws = ratio(boot, values, mask, denominator)
    return {name: point, **summarize(draws, name)}


def classify(eci, ccr, threshold):
    valid = np.isfinite(eci) & np.isfinite(ccr)
    return np.select([valid & (eci == 0) & (ccr > threshold),
                      valid & (eci == 1) & (ccr > threshold),
                      valid & (eci == 0), valid & (eci == 1)], QUADRANTS[:4], default="Missing")


def base_key(method, step):
    return (method, step) if step else ("base", 0)


def frame_stages(frame, threshold):
    stages = {}
    for key, table in frame.groupby(["method", "milestone"], sort=False):
        stage = table.set_index("question_id").sort_index().copy()
        for protocol in PROTOCOLS:
            col = f"{protocol}_group"
            stage[col] = stage[col].map(GROUP_NAMES)
            calculated = classify(stage[f"{protocol}_eci"].to_numpy(), stage.ccr_auc.to_numpy(), threshold)
            assert np.array_equal(stage[col], calculated), (key, protocol, "frozen groups")
        assert np.array_equal(stage.strict_status, np.select(
            [stage.strict.isna(), stage.strict.eq(stage.gold)], ["invalid", "correct"], default="legal_wrong"))
        stages[key] = stage
    base = stages["base", 0]
    for stage in stages.values():
        assert stage.index.is_unique and stage[["case_id", "gold"]].equals(base[["case_id", "gold"]])
        stage["correct"] = stage.strict_status.eq("correct").astype(int)
        for protocol in PROTOCOLS:
            prefix = "original" if protocol == "original_strict" else "anchored"
            start = stage[f"start_{prefix}"]
            stage[f"{protocol}_initial_correct"] = np.where(start.notna(), start.eq(stage.gold), np.nan)
    return stages


def curve_prefixes(nodes):
    t, kl = (np.array([p[field] for p in nodes]) for field in ("t", "d"))
    integrals = np.concatenate(([0.], np.cumsum(np.diff(t) * (kl[:-1] + kl[1:]) / 2)))
    return t, kl, integrals, {
        cut: (area / cut, real_n, real_n + int(interpolated), divide(t[real_n - 1] - t[0], real_n - 1),
              cut / (real_n - 1 + int(interpolated)),
              t[real_n] - t[real_n - 1] if interpolated else np.nan, interpolated)
        for cut in CURVE_CUTS if t[-1] >= cut
        for real_n in [int(np.searchsorted(t, cut, side="right"))]
        for interpolated in [t[real_n - 1] != cut]
        for area in [integrals[real_n - 1] + (cut - t[real_n - 1]) *
                     (kl[real_n - 1] + np.interp(cut, t, kl)) / 2]
    }


def load_archived_curves(task, stages, tables):
    dataset, _ = task
    question_path = ARCHIVE / "runs" / f"{dataset}-v1" / "data/test.jsonl"
    candidates = {r["question_id"]: (r["case_id"], r["answer"], tuple(r["labels"]))
                  for r in jsonl(question_path)} if question_path.is_file() else {}
    reference = dict(candidates)
    columns = ("ccr_mean", "real_nodes", "integration_nodes", "real_mean_interval",
               "mean_interval", "bracketing_interval", "interpolated")
    for (method, step), stage in stages.items():
        key = (*task, method, step)
        path = original_rollout(ARCHIVE, key)
        info = dict(dataset=dataset, model_size=task[1], method=method, milestone=step,
                    source=str(path.relative_to(ROOT)), p01_n=len(stage), raw_n=0,
                    candidate_order_verified_n=0, curve_n=0, missing_raw_n=len(stage))
        tables["input_audit"].append(info)
        stage["candidate_order_checked"] = False
        prefixes = defaultdict(dict)
        signed = {}
        if path.is_file():
            seen = set()
            for row in jsonl(path):
                qid = row["question_id"]
                saved = stage.loc[qid]
                identity = row["case_id"], row["answer"], tuple(row["labels"])
                assert qid not in seen and identity[:2] == (saved.case_id, saved.gold)
                assert row["candidate_verbalizers"] == [f" {label}" for label in identity[2]]
                assert reference.setdefault(qid, identity) == identity, (key, qid, "candidate order")
                seen.add(qid)
                nodes = row.get("CCR_curve")
                assert bool(nodes) == saved.curve_valid, (key, qid, "curve validity")
                if not nodes:
                    continue
                assert all(len(p["p_full"]) == len(p["p_blocked"]) == len(identity[2]) for p in nodes)
                t, kl, integrals, cuts = curve_prefixes(nodes)
                assert t[0] == 0 and t[-1] == saved.reasoning_tokens and np.all(np.diff(t) > 0)
                assert np.allclose([integrals[-1], integrals[-1] / t[-1], kl[-1]],
                                   [saved.ccr_auc, saved.ccr_mean, saved.endpoint_kl])
                gold = identity[2].index(saved.gold)
                full, blocked = (np.array([p[arm][gold] for p in nodes]) for arm in ("p_full", "p_blocked"))
                support = np.log(np.where(full == 0, 1e-12, full)) - np.log(np.where(blocked == 0, 1e-12, blocked))
                signed[qid] = (np.dot(np.diff(t), (support[:-1] + support[1:]) / 2) / t[-1], support[-1])
                info["curve_n"] += 1
                for cut, values in cuts.items():
                    prefixes[cut][qid] = values
            stage["candidate_order_checked"] = stage.index.isin(seen)
            info.update(raw_n=len(seen), candidate_order_verified_n=len(seen), missing_raw_n=len(stage) - len(seen))
        stage["candidate_order"] = [json.dumps(reference[q][2], ensure_ascii=False) if q in reference else None
                                    for q in stage.index]
        stage[list(SIGNED)] = pd.DataFrame.from_dict(signed, orient="index", columns=SIGNED).reindex(stage.index)
        for cut in CURVE_CUTS:
            part = pd.DataFrame.from_dict(prefixes[cut], orient="index", columns=columns).reindex(stage.index)
            for col in columns:
                stage[f"prefix_{cut}_{col}"] = part[col]


def attach_signed_metrics(stages, audit):
    base = stages["base", 0]
    if audit is not None:
        assert audit.index.is_unique and audit[["case_id", "gold"]].sort_index().equals(base[["case_id", "gold"]])
    for (method, step), stage in stages.items():
        available = audit is not None and ((method, step) in (("base", 0), ("sft", 100), ("grpo", 100)))
        if available:
            rows = audit.reindex(stage.index)
            assert np.array_equal(rows[f"{method}_strict_status"], stage.strict_status)
            assert np.allclose(rows[f"{method}_ccr_mean"], stage.ccr_mean, equal_nan=True)
            for metric in SIGNED:
                verified = rows[f"{method}_{metric}"]
                available_raw = stage[metric].notna()
                assert np.allclose(stage.loc[available_raw, metric], verified[available_raw])
                stage[metric] = stage[metric].fillna(verified)


def base_distribution(tables, tag, boot, base, protocol, threshold):
    group = base[f"{protocol}_group"].to_numpy()
    state = base.strict_status.to_numpy()
    initial = base[f"{protocol}_initial_correct"].to_numpy()
    readout_end = np.where(base.end_anchored.notna(), base.end_anchored.eq(base.gold), np.nan)
    eci = base[f"{protocol}_eci"].to_numpy()
    all_items = np.ones(len(base), dtype=bool)
    for quadrant in (*QUADRANTS, "All"):
        mask = all_items if quadrant == "All" else group == quadrant
        row = dict(**tag, protocol=protocol, base_group=quadrant, **cohort(boot, mask),
                   ccr_auc_threshold=threshold, empty=not mask.any(), small_case_count=n_cases(boot, mask) < MIN_CASES,
                   correct_n=int((mask & (state == "correct")).sum()),
                   invalid_n=int((mask & (state == "invalid")).sum()),
                   group_share=mask.mean(), classified_n=int((mask & (group != "Missing")).sum()))
        for name, values in [("strict_accuracy", base.correct.to_numpy()),
                             ("initial_accuracy", initial), ("eci_rate", eci)]:
            valid = mask & np.isfinite(values)
            row.update({f"{name}_n": int(valid.sum()), f"{name}_n_cases": n_cases(boot, valid),
                        f"{name}_coverage": divide(valid.sum(), mask.sum())})
            row.update(estimate(boot, name, values, valid))
        for name in METRICS:
            values = base.loc[mask, name].dropna()
            row.update({f"{name}_n": len(values), f"{name}_n_cases": base.loc[values.index, "case_id"].nunique(),
                        f"{name}_coverage": divide(len(values), mask.sum()),
                        f"{name}_mean": values.mean(), f"{name}_median": values.median() if len(values) else np.nan})
        for label, endpoint in [("strict", base.correct.to_numpy()), ("anchored_end", readout_end)]:
            for before, after in product((0, 1), repeat=2):
                row[f"{label}_start{before}_end{after}_n"] = int((mask & (initial == before) & (endpoint == after)).sum())
            row[f"{label}_start_end_missing_n"] = int((mask & ~(np.isfinite(initial) & np.isfinite(endpoint))).sum())
        # The strict four cells count an invalid endpoint as incorrect when the initial readout exists.
        tables["p06_base_quadrants"].append(row)


def outcome_counts(mask, b_state, t_state):
    return {f"{before}_to_{after}_n": int((mask & (b_state == before) & (t_state == after)).sum())
            for before, after in product(STATES, repeat=2)}


def fixed_gains(tables, tag, boot, stages, protocol):
    base = stages["base", 0]
    group = base[f"{protocol}_group"].to_numpy()
    b_state, b = base.strict_status.to_numpy(), base.correct.to_numpy()
    all_items = np.ones(len(base), dtype=bool)
    for method, step in product(METHODS, CHECKPOINTS):
        trained = stages[method, step]
        t_state, t = trained.strict_status.to_numpy(), trained.correct.to_numpy()
        delta = t - b
        net_total = 0
        for quadrant in (*QUADRANTS, "All"):
            mask = all_items if quadrant == "All" else group == quadrant
            counts = outcome_counts(mask, b_state, t_state)
            net = int(delta[mask].sum())
            repaired = counts["legal_wrong_to_correct_n"]
            recovered = counts["invalid_to_correct_n"]
            lost = counts["correct_to_legal_wrong_n"] + counts["correct_to_invalid_n"]
            assert repaired + recovered - lost == net
            n = int(mask.sum())
            row = dict(**tag, protocol=protocol, method=method, milestone=step, base_group=quadrant,
                       analysis="supplement" if method == "dpo" else "primary",
                       **cohort(boot, mask, mask), all_test_n=len(base), share_of_test=n / len(base),
                       paired_group_valid_n=int((mask & (group != "Missing") &
                                                trained[f"{protocol}_group"].ne("Missing").to_numpy()).sum()),
                       base_accuracy=divide(b[mask].sum(), n), trained_accuracy=divide(t[mask].sum(), n),
                       **counts, both_correct_n=int((mask & (b == 1) & (t == 1)).sum()),
                       correct_to_incorrect_n=lost, incorrect_to_correct_n=repaired + recovered,
                       both_incorrect_n=int((mask & (b == 0) & (t == 0)).sum()), net_n=net,
                       legal_repair_gain_pp=divide(100 * repaired, n), invalid_recovery_gain_pp=divide(100 * recovered, n),
                       correct_loss_gain_pp=divide(-100 * lost, n), legal_repair_test_pp=100 * repaired / len(base),
                       invalid_recovery_test_pp=100 * recovered / len(base), correct_loss_test_pp=-100 * lost / len(base))
            row["paired_group_coverage"] = divide(row["paired_group_valid_n"], n)
            row.update(estimate(boot, "gain_pp", 100 * delta, mask))
            row.update(estimate(boot, "contribution_test_pp", 100 * delta, mask, all_items))
            for name, values, eligible in [
                ("retention_rate", t, mask & (b == 1)), ("loss_rate", 1 - t, mask & (b == 1)),
                ("legal_correction_rate", t, mask & (b_state == "legal_wrong")),
                ("invalid_recovery_rate", t, mask & (b_state == "invalid")),
            ]:
                row.update({f"{name}_n": int(eligible.sum()), f"{name}_n_cases": n_cases(boot, eligible)})
                row.update(estimate(boot, name, values, eligible))
            if quadrant != "All":
                net_total += net
            else:
                assert net_total == net
            tables["p06_fixed_group_gains"].append(row)


def method_contrasts(tables, tag, boot, stages, protocol):
    base = stages["base", 0]
    group, state = base[f"{protocol}_group"].to_numpy(), base.strict_status.to_numpy()
    for (left, right), step in product(PAIRS, CHECKPOINTS):
        contrast = dict(**tag, protocol=protocol, method_a=left, method_b=right, milestone=step,
                        analysis="primary" if (left, right) == PAIRS[0] else "supplement")
        a, b = (stages[m, step].correct.to_numpy() for m in (left, right))
        values = 100 * (a - b)
        group_results = {}
        for quadrant in (*QUADRANTS, "All"):
            mask = np.ones(len(base), dtype=bool) if quadrant == "All" else group == quadrant
            point, draws = ratio(boot, values, mask)
            group_results[quadrant] = (point, draws, mask)
            obs = dict(**contrast, base_group=quadrant, **cohort(boot, mask, mask),
                       share_of_test=mask.mean(), only_a_correct_n=int((mask & (a > b)).sum()),
                       only_b_correct_n=int((mask & (b > a)).sum()),
                       both_correct_n=int((mask & (a == 1) & (b == 1)).sum()),
                       both_incorrect_n=int((mask & (a == 0) & (b == 0)).sum()),
                       accuracy_diff_pp=point, **summarize(draws, "accuracy_diff_pp"))
            contributing = 0
            for label, s in zip(("retention", "legal_correction", "invalid_recovery"), STATES):
                eligible = mask & (state == s)
                diff = estimate(boot, "rate_diff_pp", values, eligible)
                obs.update({f"{label}_{k}": v for k, v in diff.items()})
                part = int((a - b)[eligible].sum())
                contributing += part
                tables["p06_correction_retention"].append(dict(
                    **contrast, base_group=quadrant, component=label, **cohort(boot, eligible, mask),
                    a_correct_n=int(a[eligible].sum()), b_correct_n=int(b[eligible].sum()),
                    a_rate=divide(a[eligible].sum(), eligible.sum()), b_rate=divide(b[eligible].sum(), eligible.sum()),
                    **diff, net_questions_diff=part, contribution_group_pp=divide(100 * part, mask.sum()),
                    contribution_test_pp=100 * part / len(base)))
            assert contributing == (a - b)[mask].sum()
            tables["p06_method_contrasts"].append(obs)
        for g1, g2 in GROUP_PAIRS:
            p1, d1, m1 = group_results[g1]
            p2, d2, m2 = group_results[g2]
            observed, draws = p1 - p2, d1 - d2
            finite = draws[np.isfinite(draws)]
            # Centered bootstrap under a zero interaction null, using the same draws for both groups.
            p_value = divide(1 + (np.abs(finite - observed) >= abs(observed) - 1e-10).sum(),
                             1 + len(finite)) if len(finite) else np.nan
            tables["p06_interaction_tests"].append(dict(
                **contrast, group_a=g1, group_b=g2, group_a_n=int(m1.sum()), group_b_n=int(m2.sum()),
                group_a_cases=n_cases(boot, m1), group_b_cases=n_cases(boot, m2),
                group_a_diff_pp=p1, group_b_diff_pp=p2, interaction_pp=observed, p_raw=p_value,
                **summarize(draws, "interaction_pp")))


def holm(rows):
    families = defaultdict(list)
    for row in rows:
        family = (row["protocol"], row["method_a"], row["method_b"])
        row["holm_family"] = "/".join(family)
        row["p_holm"] = np.nan
        families[family].append(row)
    for family in families.values():
        tested = sorted((r for r in family if np.isfinite(r["p_raw"])), key=lambda r: r["p_raw"])
        for r in family:
            r["holm_tested_n"] = len(tested)
        adjusted = 0.
        for index, row in enumerate(tested):
            adjusted = min(1., max(adjusted, (len(tested) - index) * row["p_raw"]))
            row["p_holm"] = adjusted


def transition_tables(tables, tag, boot, stages, protocol):
    group_col = f"{protocol}_group"
    paths = (("persist_correct", "correct", "correct"), ("corrected", "legal_wrong", "correct"),
             ("lost_correct", "correct", "legal_wrong"), ("persist_wrong", "legal_wrong", "legal_wrong"))
    for method, (start, end) in product(METHODS, INTERVALS):
        source, target = (stages[base_key(method, step)] for step in (start, end))
        origin, destination = (frame[group_col].to_numpy() for frame in (source, target))
        s, t = (frame.strict_status.to_numpy() for frame in (source, target))
        delta = target.correct.to_numpy() - source.correct.to_numpy()
        invalid = (s == "invalid") | (t == "invalid")
        metrics = (f"{protocol}_eci", *METRICS, *SIGNED)
        differences = {metric: target[metric].to_numpy() - source[metric].to_numpy() for metric in metrics}
        config = dict(**tag, protocol=protocol, method=method, from_step=start, to_step=end,
                      analysis="supplement" if method == "dpo" else "primary")
        count = net = 0
        full = np.ones(len(source), dtype=bool)
        for a in QUADRANTS:
            eligible = origin == a
            for b in QUADRANTS:
                mask = eligible & (destination == b)
                info = dict(**config, from_group=a, to_group=b, **cohort(boot, mask, eligible),
                            source_n=int(eligible.sum()), source_n_cases=n_cases(boot, eligible),
                            both_group_valid_n=int((mask & (origin != "Missing") & (destination != "Missing")).sum()),
                            destination_group_coverage=divide((eligible & (destination != "Missing")).sum(), eligible.sum()))
                # A zero count within an observed origin is a zero transition rate.
                rate = estimate(boot, "transition_rate", mask, eligible)
                performance = estimate(boot, "gain_pp", 100 * delta, mask)
                contribution = estimate(boot, "contribution_test_pp", 100 * delta, mask, full)
                path_net = int(delta[mask].sum())
                count += int(mask.sum())
                net += path_net
                tables["p07_transition_counts"].append(dict(**info, net_n=path_net, **performance, **contribution))
                tables["p07_transition_rates"].append(dict(**info, **rate, **performance, **contribution))
                states = [(name, (s == before) & (t == after)) for name, before, after in paths]
                states.append(("invalid_either", invalid))
                counts = outcome_counts(mask, s, t)
                assert sum((mask & subset).sum() for _, subset in states) == mask.sum()
                counts_by_path = {name + "_n": int((mask & subset).sum()) for name, subset in states}
                for name, subset in [("all", full), *states]:
                    part = mask & subset
                    result = dict(**config, from_group=a, to_group=b, correctness_path=name,
                                  **cohort(boot, part, mask), path_n=int(mask.sum()),
                                  **estimate(boot, "gain_pp", 100 * delta, part))
                    if name == "all":
                        result.update(counts)
                        result.update(counts_by_path)
                    for metric, change in differences.items():
                        label = "eci" if metric == metrics[0] else metric
                        matched = part & np.isfinite(change)
                        result.update({f"{label}_{k}": v for k, v in cohort(boot, matched, part).items()})
                        result.update(estimate(boot, f"delta_{label}", change, matched))
                    tables["p07_transition_correctness"].append(result)
        assert count == len(source) and net == delta.sum()


def direction_contrast(boot, group, left, right, origin, target, coverage_scope):
    eligible = group == origin
    mask = eligible if coverage_scope == "fixed_origin" else eligible & (left != "Missing") & (right != "Missing")
    a, b = left == target, right == target
    return dict(from_group=origin, to_group=target, coverage_scope=coverage_scope, **cohort(boot, mask, eligible),
                method_a="sft", method_b="grpo",
                sft_transition_n=int((mask & a).sum()), grpo_transition_n=int((mask & b).sum()),
                both_transition_n=int((mask & a & b).sum()), only_sft_n=int((mask & a & ~b).sum()),
                only_grpo_n=int((mask & ~a & b).sum()),
                sft_missing_n=int((eligible & (left == "Missing")).sum()),
                grpo_missing_n=int((eligible & (right == "Missing")).sum()),
                sft_rate=divide(a[mask].sum(), mask.sum()), grpo_rate=divide(b[mask].sum(), mask.sum()),
                **estimate(boot, "probability_diff_pp", 100 * (a.astype(int) - b), mask))


def trajectories(tables, tag, boot, stages, protocol):
    col = f"{protocol}_group"
    base = stages["base", 0]
    origin = base[col].to_numpy()
    for start, target in [("Q4", "Q2"), ("Q2", "Q4")]:
        mask = origin == start
        for method in METHODS:
            labels = np.column_stack([stages[method, step][col] for step in CHECKPOINTS])
            state = np.column_stack([stages[method, step].correct for step in CHECKPOINTS])
            visit = labels == target
            visited_before = np.cumsum(visit, axis=1) - visit > 0
            for index, step in enumerate((0, *CHECKPOINTS)):
                if step == 0 and method != METHODS[0]:
                    continue
                frame = stages[base_key(method, step)]
                destination = frame[col].to_numpy()
                t = frame.correct.to_numpy()
                b = base.correct.to_numpy()
                row = dict(**tag, protocol=protocol, method=method if step else "base", milestone=step,
                           from_group=start, tracked_target=target, **cohort(boot, mask, mask),
                           valid_destination_n=int((mask & (destination != "Missing")).sum()),
                           strict_correct_n=int(t[mask].sum()), invalid_n=int((mask & frame.strict_status.eq("invalid")).sum()),
                           both_correct_n=int((mask & (t == 1) & (b == 1)).sum()),
                           new_correct_n=int((mask & (t > b)).sum()), lost_correct_n=int((mask & (t < b)).sum()),
                           **estimate(boot, "accuracy", t, mask),
                           **estimate(boot, "accuracy_change_pp", 100 * (t - b), mask),
                           **estimate(boot, "target_rate", destination == target, mask))
                row.update({f"{q}_n": int((mask & (destination == q)).sum()) for q in QUADRANTS})
                if step:
                    j = index - 1
                    row.update(ever_visited_target_n=int((mask & visit[:, :index].any(axis=1)).sum()),
                               left_target_n=int((mask & visited_before[:, j] & ~visit[:, j]).sum()),
                               returned_to_base_group_n=int((mask & visited_before[:, j] & (labels[:, j] == start)).sum()),
                               any_return_to_base_group_n=int((mask & (visited_before[:, :index] &
                                                                     (labels[:, :index] == start)).any(axis=1)).sum()),
                               always_correct_through_step_n=int((mask & (b == 1) & state[:, :index].all(axis=1)).sum()))
                for metric in METRICS:
                    values, base_values = frame[metric].to_numpy(), base[metric].to_numpy()
                    valid = mask & np.isfinite(values)
                    matched = valid & np.isfinite(base_values)
                    row.update({f"{metric}_{k}": v for k, v in cohort(boot, valid, mask).items()})
                    row.update(estimate(boot, f"{metric}_mean", values, valid))
                    row.update(estimate(boot, f"{metric}_change", values - base_values, matched))
                    row[f"{metric}_change_n"] = int(matched.sum())
                    row[f"{metric}_higher_than_base_n"] = int((matched & (values > base_values)).sum())
                    if step and method == "sft":
                        control = stages["grpo", step][metric].to_numpy()
                        common = valid & np.isfinite(control)
                        row[f"{metric}_sft_grpo_n"] = int(common.sum())
                        row[f"{metric}_sft_higher_than_grpo_n"] = int((common & (values > control)).sum())
                tables["p07_q4_trajectories"].append(row)
            if protocol == MAIN:
                for path in sorted({tuple(row) for row in labels[mask]}):
                    on_path = mask & (labels == path).all(axis=1)
                    tables["p07_direction_histories"].append(dict(
                        **tag, method=method, base_group=start, group_25=path[0], group_50=path[1], group_100=path[2],
                        **cohort(boot, on_path, mask),
                        ever_returned_n=int((on_path & (visited_before & (labels == start)).any(axis=1)).sum()),
                        always_correct_n=int((on_path & (base.correct == 1) & state.all(axis=1)).sum())))
        for step, scope in product(CHECKPOINTS, ("fixed_origin", "both_destinations_valid")):
            a, b = (stages[m, step][col].to_numpy() for m in PAIRS[0])
            tables["p07_direction_contrasts"].append(dict(**tag, protocol=protocol, milestone=step,
                                                           **direction_contrast(boot, origin, a, b, start, target, scope)))


def correlation(boot, x, y, mask, with_interval):
    """Spearman correlation with weighted midranks for ties in case resamples."""
    x, y = x[mask], y[mask]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.full(REPS, np.nan)
    point = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
    if not with_interval or n_cases(boot, mask) < MIN_CASES:
        return point, np.full(REPS, np.nan)
    weights = np.ascontiguousarray(boot.weights[:, boot.index[mask]])
    total = weights.sum(axis=1, keepdims=True)
    centered_ranks = []
    for values in (x, y):
        order = values.argsort(kind="stable")
        sorted_values = values[order]
        first = np.searchsorted(sorted_values, values, side="left")
        last = np.searchsorted(sorted_values, values, side="right")
        cumulative = np.pad(weights[:, order].cumsum(axis=1), ((0, 0), (1, 0)))
        centered_ranks.append((cumulative[:, first] + cumulative[:, last] - total) / 2)
    a, b = centered_ranks
    return point, sampled_ratio((weights * a * b).sum(axis=1),
                                np.sqrt((weights * a * a).sum(axis=1) * (weights * b * b).sum(axis=1)))


def distribution(values, stem):
    if len(values):
        q1, median, q3 = np.quantile(values, [.25, .5, .75])
        return {f"{stem}_mean": values.mean(), f"{stem}_q1": q1, f"{stem}_median": median, f"{stem}_q3": q3}
    return {f"{stem}_{suffix}": np.nan for suffix in ("mean", "q1", "median", "q3")}


def continuous_metrics(tables, tag, boot, stages, step, common, scopes):
    for scope, eligible in scopes.items():
        for left, right in (("sft", "base"), ("grpo", "base"), ("sft", "grpo")):
            a, b = (stages[base_key(method, 0 if method == "base" else step)] for method in (left, right))
            mask = eligible & common
            length_a, length_b = a.reasoning_tokens.to_numpy(), b.reasoning_tokens.to_numpy()
            length_change = length_a - length_b
            ident = dict(**tag, milestone=step, scope=scope, method_a=left, method_b=right,
                         **cohort(boot, mask, eligible))
            for metric in METRICS:
                av, bv = a[metric].to_numpy(), b[metric].to_numpy()
                delta = av - bv
                # Give bootstrap intervals for change/length correlations on the two prespecified broad cohorts.
                with_interval = scope in ("all", "base_Q4")
                rho, draws = correlation(boot, delta, length_change, mask, with_interval and metric != "reasoning_tokens")
                row = dict(**ident, metric=metric, **distribution(av[mask], "a"), **distribution(bv[mask], "b"),
                           **distribution(delta[mask], "difference"), **estimate(boot, "difference", delta, mask),
                           positive_share=divide((delta[mask] > 0).sum(), mask.sum()),
                           negative_share=divide((delta[mask] < 0).sum(), mask.sum()),
                           zero_share=divide((delta[mask] == 0).sum(), mask.sum()),
                           spearman_delta_vs_length_delta=rho,
                           **summarize(draws, "spearman_delta_vs_length_delta"))
                if metric != "reasoning_tokens":
                    for label, values, length in [("a", av, length_a), ("b", bv, length_b)]:
                        rho, _ = correlation(boot, values, length, mask, False)
                        row[f"spearman_{label}_vs_length"] = rho
                tables["p08_continuous_metrics"].append(row)
            mean_a, mean_b = a.ccr_mean.to_numpy(), b.ccr_mean.to_numpy()
            length_term = (mean_a + mean_b) / 2 * length_change
            strength_term = (length_a + length_b) / 2 * (mean_a - mean_b)
            auc_diff = a.ccr_auc.to_numpy() - b.ccr_auc.to_numpy()
            assert np.allclose((length_term + strength_term)[mask], auc_diff[mask])
            tables["p08_auc_length_decomposition"].append(dict(
                **ident, **estimate(boot, "auc_difference", auc_diff, mask),
                **estimate(boot, "length_component", length_term, mask),
                **estimate(boot, "mean_component", strength_term, mask)))


def adjusted_method_difference(boot, base, sft, grpo, mask):
    """OLS on paired observations, refit using case-multiplicity weighted normal equations."""
    subset = [frame.loc[mask] for frame in (base, sft, grpo)]
    b, s, g = subset
    n = len(b)
    if not n:
        return np.nan, np.full(REPS, np.nan), 0, 0
    y = np.r_[s.ccr_mean - b.ccr_mean, g.ccr_mean - b.ccr_mean]
    common = np.column_stack((b.ccr_mean, np.log(b.reasoning_tokens), b.anchored_strict_initial_correct, b.correct))
    log_ratios = np.r_[np.log(s.reasoning_tokens / b.reasoning_tokens), np.log(g.reasoning_tokens / b.reasoning_tokens)]
    covariates = np.column_stack((np.tile(common, (2, 1)), log_ratios))
    # A constant nuisance variable carries no adjustment within this cohort.
    covariates = covariates[:, np.ptp(covariates, axis=0) > 0]
    covariates = (covariates - covariates.mean(axis=0)) / covariates.std(axis=0)
    x = np.column_stack((np.ones(2 * n), np.repeat([1., 0.], n), covariates))
    rank = np.linalg.matrix_rank(x)
    parameters = x.shape[1]
    draws = np.full(REPS, np.nan)
    if rank < parameters:
        return np.nan, draws, rank, parameters
    point = np.linalg.lstsq(x, y, rcond=None)[0][1]
    if n_cases(boot, mask) >= MIN_CASES:
        gram = x[:, :, None] * x[:, None, :]
        rhs = x * y[:, None]
        gram_by_q = (gram[:n] + gram[n:]).reshape(n, -1)
        rhs_by_q = rhs[:n] + rhs[n:]
        totals = boot.totals(*gram_by_q.T, *rhs_by_q.T, indices=np.flatnonzero(mask)).T
        matrices, vectors = totals[:, :-parameters].reshape(-1, parameters, parameters), totals[:, -parameters:]
        eigenvalues = np.linalg.eigvalsh(matrices)
        full_rank = eigenvalues[:, 0] > eigenvalues[:, -1] * 1e-12
        draws[full_rank] = np.linalg.solve(matrices[full_rank], vectors[full_rank, :, None])[:, 1, 0]
    return point, draws, rank, parameters


def length_controls(tables, tag, boot, stages, step, common, origin, threshold):
    base, sft, grpo = (stages[key] for key in (("base", 0), ("sft", step), ("grpo", step)))
    b_len, s_len, g_len = (frame.reasoning_tokens.to_numpy() for frame in (base, sft, grpo))
    positive = (b_len > 0) & (s_len > 0) & (g_len > 0)
    length_ratio = sampled_ratio(s_len, g_len)
    diff = sft.ccr_mean.to_numpy() - grpo.ccr_mean.to_numpy()
    for scope, eligible in [("all", np.ones(len(base), dtype=bool)), ("base_Q4", origin == "Q4")]:
        observed = common & positive & eligible
        ident = dict(**tag, milestone=step, scope=scope, scope_n=int(eligible.sum()),
                     **estimate(boot, "unadjusted_difference", diff, observed))
        for low, high in [(np.nan, np.nan), (.9, 1.1), (.8, 1.2), (.7, 1.3)]:
            mask = observed if np.isnan(low) else observed & (length_ratio >= low) & (length_ratio <= high)
            tables["p08_length_controls"].append(dict(
                **ident, analysis="unrestricted" if np.isnan(low) else "length_ratio_subset", ratio_min=low, ratio_max=high,
                **cohort(boot, mask, observed), coverage_of_scope=divide(mask.sum(), eligible.sum()),
                **estimate(boot, "difference", diff, mask)))
        mask = observed & base.anchored_strict_initial_correct.notna().to_numpy()
        point, draws, rank, parameters = adjusted_method_difference(boot, base, sft, grpo, mask)
        ident.update(estimate(boot, "unadjusted_difference", diff, mask))
        tables["p08_length_controls"].append(dict(
            **ident, analysis="adjusted_ols", **cohort(boot, mask, observed),
            coverage_of_scope=divide(mask.sum(), eligible.sum()), difference=point, design_rank=rank,
            n_parameters=parameters, **summarize(draws, "difference")))
    for method, trained in [("sft", sft), ("grpo", grpo), ("dpo", stages["dpo", step])]:
        eligible = origin == "Q4"
        eci = trained.anchored_strict_eci.to_numpy()
        ccr_mean = trained.ccr_mean.to_numpy()
        mask = eligible & np.isfinite(eci) & np.isfinite(ccr_mean) & (b_len > 0)
        observed = trained.anchored_strict_group.eq("Q2").to_numpy()
        frozen = (eci == 1) & (ccr_mean * b_len > threshold)
        tables["p08_auc_at_base_length"].append(dict(
            **tag, milestone=step, method=method, threshold=threshold, **cohort(boot, mask, eligible),
            observed_q2_n=int((mask & observed).sum()), at_base_length_q2_n=int((mask & frozen).sum()),
            observed_only_n=int((mask & observed & ~frozen).sum()),
            at_base_length_only_n=int((mask & ~observed & frozen).sum()),
            **estimate(boot, "observed_q2_rate", observed, mask),
            **estimate(boot, "at_base_length_q2_rate", frozen, mask),
            **estimate(boot, "observed_minus_at_base_length_pp", 100 * (observed.astype(int) - frozen), mask)))


def curve_comparison(tables, tag, boot, stages, step):
    for cut in CURVE_CUTS:
        for family, methods, pairs in [
            ("base_sft_grpo", ("base", "sft", "grpo"), (("sft", "base"), ("grpo", "base"), ("sft", "grpo"))),
            ("base_dpo", ("base", "dpo"), (("dpo", "base"),)),
        ]:
            frames = {m: stages[base_key(m, 0 if m == "base" else step)] for m in methods}
            long_enough = np.logical_and.reduce([f.reasoning_tokens.to_numpy() >= cut for f in frames.values()])
            col = f"prefix_{cut}_ccr_mean"
            mask = long_enough & np.logical_and.reduce([f[col].notna().to_numpy() for f in frames.values()])
            for left, right in pairs:
                a, b = frames[left], frames[right]
                result = dict(**tag, milestone=step, cutoff_tokens=cut, cohort=family, method_a=left, method_b=right,
                              length_eligible_n=int(long_enough.sum()), **cohort(boot, mask),
                              coverage_given_length=divide(mask.sum(), long_enough.sum()),
                              **distribution(a.loc[mask, col].to_numpy(), "a"),
                              **distribution(b.loc[mask, col].to_numpy(), "b"),
                              **estimate(boot, "difference", a[col].to_numpy() - b[col].to_numpy(), mask))
                for label, frame in [("a", a), ("b", b)]:
                    for name in ("real_nodes", "integration_nodes", "real_mean_interval",
                                 "mean_interval", "bracketing_interval"):
                        values = frame.loc[mask, f"prefix_{cut}_{name}"]
                        result[f"{label}_{name}_mean"] = values.mean()
                        result[f"{label}_{name}_min"] = values.min()
                        result[f"{label}_{name}_max"] = values.max()
                    result[f"{label}_interpolated_n"] = int(frame.loc[mask, f"prefix_{cut}_interpolated"].sum())
                tables["p08_equal_length_curves"].append(result)


def threshold_sensitivity(tables, tag, boot, stages, task, threshold, frozen):
    path = original_rollout(ARCHIVE, (*task, "base", 0)).with_name("dev.jsonl")
    dev_path = path.relative_to(ROOT)
    specs = [("frozen_auc", "ccr_auc", .5, threshold, int(frozen.valid_ccr), int(frozen.dev_rows))]
    if path.is_file():
        dev = pd.DataFrame([{k: row.get(k) for k in ("question_id", "split", "CCR_AUC", "CCR_mean")}
                            for row in jsonl(path)])
        assert dev.question_id.is_unique and dev.split.eq("dev").all()
        assert not stages["base", 0].index.intersection(dev.question_id).size
        assert len(dev) == frozen.dev_rows and dev.CCR_AUC.count() == frozen.valid_ccr
        assert np.isclose(dev.CCR_AUC.median(), threshold, rtol=1e-12)
        for metric in ("CCR_AUC", "CCR_mean"):
            for percentile in (.4, .5, .6):
                valid = dev[metric].dropna()
                specs.append((f"{metric.lower()}_dev_p{int(percentile * 100)}", metric.lower(),
                              percentile, valid.quantile(percentile), len(valid), len(dev)))
    for definition, metric, percentile, value, dev_n, dev_total in specs:
        info = dict(**tag, protocol=MAIN, definition=definition, metric=metric, quantile=percentile,
                    threshold=value, dev_n=dev_n, dev_total_n=dev_total, dev_source=str(dev_path),
                    dev_source_available=path.is_file())
        groups = {key: classify(frame.anchored_strict_eci.to_numpy(), frame[metric].to_numpy(), value)
                  for key, frame in stages.items()}
        base = groups["base", 0]
        for method, (start, end) in product(METHODS, INTERVALS):
            a, b = (groups[base_key(method, step)] for step in (start, end))
            for ga, gb in product(QUADRANTS, repeat=2):
                eligible = a == ga
                mask = eligible & (b == gb)
                rate = dict(transition_rate=divide(mask.sum(), eligible.sum()))
                if (ga, gb) in (("Q4", "Q2"), ("Q2", "Q4")):
                    rate = estimate(boot, "transition_rate", mask, eligible)
                tables["p08_threshold_sensitivity"].append(dict(
                    **info, analysis="transition", method=method, from_step=start, to_step=end,
                    from_group=ga, to_group=gb, **cohort(boot, mask, eligible), source_n_cases=n_cases(boot, eligible),
                    destination_valid_n=int((eligible & (b != "Missing")).sum()), **rate))
        for step, (origin, target) in product(CHECKPOINTS, [("Q4", "Q2"), ("Q2", "Q4")]):
            tables["p08_threshold_sensitivity"].append(dict(
                **info, analysis="paired_method_contrast", from_step=0, to_step=step,
                **direction_contrast(boot, base, groups["sft", step], groups["grpo", step], origin, target,
                                     "fixed_origin")))


def run(output):
    thresholds = read_thresholds(THRESHOLDS)
    frozen = pd.read_csv(THRESHOLDS)
    frozen["dataset"] = frozen.dataset.str.lower()
    frozen["model_size"] = frozen.model.str.lower().str.split("-").str[-1]
    frozen = frozen.set_index(["dataset", "model_size"])
    questions = pd.read_csv(P0 / "p01_questions.csv")
    signed_path = P0 / "p05/p05_question_level_ccr_delta.csv"
    audit = pd.read_csv(signed_path) if signed_path.is_file() else None
    assert set(questions.groupby(["dataset", "model_size", "method", "milestone"]).groups) == set(STAGES)
    assert len(questions) == 32_000
    tables = defaultdict(list)
    question_frames = []
    for task, frame in questions.groupby(["dataset", "model_size"], sort=False):
        tag = dict(zip(("dataset", "model_size"), task))
        print(f"{task[0]} {task[1]}: pair P01, raw curves and P05", flush=True)
        stages = frame_stages(frame, thresholds[task])
        base = stages["base", 0]
        assert len(base) == 800 and base.case_id.notna().all()
        boot = CaseBootstrap(base.case_id.to_numpy(), REPS, SEED)
        boot.weights = np.asfortranarray(boot.weights)
        load_archived_curves(task, stages, tables)
        signed = audit.loc[(audit.dataset == task[0]) & (audit.model_size == task[1])].set_index("question_id") if audit is not None else None
        attach_signed_metrics(stages, signed)
        for protocol in PROTOCOLS:
            print(f"{task[0]} {task[1]}: gains and transitions ({protocol})", flush=True)
            base_distribution(tables, tag, boot, base, protocol, thresholds[task])
            fixed_gains(tables, tag, boot, stages, protocol)
            method_contrasts(tables, tag, boot, stages, protocol)
            transition_tables(tables, tag, boot, stages, protocol)
            trajectories(tables, tag, boot, stages, protocol)
        print(f"{task[0]} {task[1]}: continuous metrics and length sensitivity", flush=True)
        group = base.anchored_strict_group.to_numpy()
        full = np.ones(len(base), dtype=bool)
        for step in CHECKPOINTS:
            sft, grpo = (stages[m, step] for m in ("sft", "grpo"))
            common = np.logical_and.reduce([np.isfinite(f[list(METRICS)].to_numpy()).all(axis=1) &
                                             f.curve_valid.to_numpy() for f in (base, sft, grpo)])
            q4_sft = (group == "Q4") & sft.anchored_strict_group.eq("Q2").to_numpy()
            q4_grpo = (group == "Q4") & grpo.anchored_strict_group.eq("Q2").to_numpy()
            scopes = {"all": full, **{f"base_{q}": group == q for q in QUADRANTS},
                      "base_correct": base.correct.eq(1).to_numpy(),
                      "base_legal_wrong": base.strict_status.eq("legal_wrong").to_numpy(),
                      "common_correct": (base.correct & sft.correct & grpo.correct).astype(bool).to_numpy(),
                      "Q4_to_Q2_either": q4_sft | q4_grpo, "Q4_to_Q2_sft": q4_sft,
                      "Q4_to_Q2_grpo": q4_grpo, "Q4_to_Q2_both": q4_sft & q4_grpo}
            continuous_metrics(tables, tag, boot, stages, step, common, scopes)
            length_controls(tables, tag, boot, stages, step, common, group, thresholds[task])
            if any(f.prefix_32_ccr_mean.notna().any() for f in stages.values()):
                curve_comparison(tables, tag, boot, stages, step)
        threshold_sensitivity(tables, tag, boot, stages, task, thresholds[task], frozen.loc[task])
        for stage in stages.values():
            for protocol in PROTOCOLS:
                stage[f"base_{protocol}_group"] = base[f"{protocol}_group"]
            for field in (*METRICS, *SIGNED, *(f"{p}_eci" for p in PROTOCOLS), "correct"):
                stage[f"delta_base_{field}"] = stage[field] - base[field]
            stage["ccr_auc_threshold"] = thresholds[task]
            stage["base_strict_status"] = base.strict_status
            question_frames.append(stage.reset_index())
    holm(tables["p06_interaction_tests"])
    output.mkdir(parents=True, exist_ok=True)
    data = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    data["question_level_results"] = pd.concat(question_frames, ignore_index=True)
    for name, table in data.items():
        table.to_csv(output / f"{name}.csv", index=False, na_rep="NA")
    from scripts.plot_p06_p08_analysis import plot_all
    plot_all(data, output)
    print(f"Wrote {len(data)} tables and five figures to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=P0 / "p06_p08")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)


if __name__ == "__main__":
    main()
