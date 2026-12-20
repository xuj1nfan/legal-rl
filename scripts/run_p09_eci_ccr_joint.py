"""Analyze frozen ECI, CCR and answer trajectories using existing CPU-only data."""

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
from threadpoolctl import threadpool_limits

from scripts.run_p06_p08_analysis import (
    CHECKPOINTS, MIN_CASES, P0, REPS, cohort, curve_prefixes, divide, n_cases,
    sampled_ratio, summarize,
)
from scripts.run_research_p0 import CaseBootstrap, SEED, eci, parse_answer, readout, required
from scripts.section3_offline_data import ARCHIVE, ROOT, STAGES, jsonl, original_rollout

SOURCE = P0 / "p06_p08/question_level_results.csv"
OUTPUT = P0 / "p09_eci_ccr_joint"
ECI = "anchored_strict_eci"
Q = "anchored_strict_group"
KEYS = ["dataset", "model_size", "method", "milestone"]
PRIMARY = ("base", "sft", "grpo")
FLAGS = ("0", "1", "missing")
BEHAVIORS = ("retained_correct", "corrected", "harmed", "kept_original_error",
             "switched_error", "invalid", "missing_start")
CONTINUOUS = ("ccr_mean", "ccr_auc", "delta_gold_mean", "delta_gold_end", "reasoning_tokens",
              "ccr_mean_80", "delta_gold_mean_80", "prefix_64_ccr_mean", "prefix_64_gold_mean",
              "start_margin", "end_margin", "start_gold_gap", "end_gold_gap")
LANDMARKS = (
    "slja9_base_q4", "slja9_sft_q2_grpo_q4", "lex4_base_q4",
    "lex4_sft_q1_to_q2", "lex9_grpo_q4_to_q4", "lex9_grpo_q4_repaired",
    "lex9_all", "lex9_sft_only_correct", "lex9_grpo_only_correct",
)


def stats(boot, columns, mask, denominator=None):
    """Paired case means, or additive contributions over a larger denominator."""
    denom = mask if denominator is None else denominator
    names = list(columns)
    values = np.column_stack(list(columns.values()))[mask].astype(float)
    assert np.isfinite(values).all() and not (mask & ~denom).any()
    count = int(denom.sum())
    sums = values.sum(axis=0)
    draws = np.full((len(names), REPS), np.nan)
    # An additive contribution is defined on the parent denominator, including zero rows.
    if n_cases(boot, denom) >= MIN_CASES:
        indices = np.flatnonzero(denom)
        reduced = np.zeros((len(indices), len(names)))
        reduced[mask[denom]] = values
        den_draw, *num_draws = boot.totals(np.ones(len(indices)), *reduced.T, indices=indices)
        draws = sampled_ratio(np.asarray(num_draws), den_draw)
    return {key: val for name, total, draw in zip(names, sums, draws)
            for key, val in {name: divide(total, count), **summarize(draw, name)}.items()}


def prefix_mean(t, values, end):
    inside = t < end
    x = np.r_[t[inside], end]
    y = np.r_[values[inside], np.interp(end, t, values)]
    return np.dot(np.diff(x), (y[:-1] + y[1:]) / 2) / end


def raw_extras(key, saved, archive_root):
    archived = original_rollout(archive_root, key)
    path = archived if archived.is_file() else original_rollout(ROOT, key)
    rows = {}
    for raw in jsonl(path):
        qid, labels, gold = raw["question_id"], raw["labels"], raw["answer"]
        ref = saved.loc[qid]
        required(qid not in rows and (raw["case_id"], gold, labels) ==
                 (ref.case_id, ref.gold, json.loads(ref.candidate_order)), f"{key}/{qid}: identity")
        required(raw["scoring_anchor"] == "[最终结论]" and raw["CCR_temperature"] == 1.5
                 and not raw["length_norm"] and raw["candidate_protocol"] == "fixed-verbalizer-v2"
                 and raw["candidate_verbalizers"] == [f" {label}" for label in labels], f"{key}/{qid}: protocol")
        strict, _, status = parse_answer(raw, key[0])
        required(status == ref.parse_status and (strict or "") == (ref.strict if pd.notna(ref.strict) else ""),
                 f"{key}/{qid}: strict label")
        nodes = raw.get("CCR_curve")
        assert bool(nodes) == ref.curve_valid
        result = rows[qid] = {}
        if not nodes:
            continue
        t, kl, auc, cuts = curve_prefixes(nodes)
        full = np.asarray([node["p_full"] for node in nodes])
        blocked = np.asarray([node["p_blocked"] for node in nodes])
        assert t[0] == 0 and t[-1] == ref.reasoning_tokens > 0 and (np.diff(t) > 0).all()
        assert np.array_equal(full[0], blocked[0])
        assert np.allclose([auc[-1], auc[-1] / t[-1], kl[-1]],
                           [ref.ccr_auc, ref.ccr_mean, ref.endpoint_kl], rtol=1e-8, atol=1e-10)
        start, end = (readout(labels, p) for p in (full[0], full[-1]))
        assert (start.first, end.first, eci(start, strict), eci(start, end.first)) == (
            ref.start_anchored, ref.end_anchored, ref[ECI], ref.anchored_end_eci)
        assert (len(start.top) > 1, len(end.top) > 1) == (
            ref.start_anchored_tie, ref.end_anchored_tie)
        index = labels.index(gold)
        challengers = np.arange(len(labels)) != index
        for name, distribution, rd in (("start", full[0], start), ("end", full[-1], end)):
            result.update({f"{name}_margin": rd.margin, f"{name}_gold_probability": distribution[index],
                           f"{name}_gold_gap": distribution[index] - distribution[challengers].max(),
                           f"{name}_strict_probability": distribution[labels.index(strict)]})
        pf, pb = full[:, index], blocked[:, index]
        support = np.log(np.maximum(pf, 1e-12)) - np.log(np.maximum(pb, 1e-12))
        # P0.8 used zero-only clipping. Check the exact convention before using the frozen floor.
        historical = np.log(np.where(pf == 0, 1e-12, pf)) - np.log(np.where(pb == 0, 1e-12, pb))
        assert np.allclose([prefix_mean(t, historical, t[-1]), historical[-1]],
                           [ref.delta_gold_mean, ref.delta_gold_end], rtol=1e-8, atol=1e-10)
        result.update(delta_gold_mean=prefix_mean(t, support, t[-1]), delta_gold_end=support[-1],
                      delta_gold_mean_80=prefix_mean(t, support, .8 * t[-1]),
                      ccr_mean_80=prefix_mean(t, kl, .8 * t[-1]),
                      gold_floor_full_n=(pf < 1e-12).sum(), gold_floor_blocked_n=(pb < 1e-12).sum(),
                      gold_nonzero_floor_n=((pf > 0) & (pf < 1e-12)).sum() +
                      ((pb > 0) & (pb < 1e-12)).sum())
        if 64 in cuts:
            assert np.isclose(cuts[64][0], ref.prefix_64_ccr_mean)
            result["prefix_64_gold_mean"] = prefix_mean(t, support, 64)
        else:
            assert pd.isna(ref.prefix_64_ccr_mean)
    required(set(rows) == set(saved.index), f"{key}: incomplete local raw data")
    extras = pd.DataFrame.from_dict(rows, orient="index").reindex(saved.index)
    stage = saved.assign(**{name: extras[name] for name in extras})
    for label, field in (("I", "start_anchored"), ("T", "end_anchored")):
        stage[label] = np.where(stage[field].notna(), stage[field].eq(stage.gold), np.nan)
    stage["F"] = stage.correct.astype(int)
    stage["strict_behavior"] = behavior(stage, "strict")
    stage["readout_behavior"] = behavior(stage, "end_anchored")
    audit = dict(zip(KEYS, key), source=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                 rows=len(stage), cases=stage.case_id.nunique(), strict_invalid_n=stage.strict.isna().sum(),
                 missing_start_n=stage.I.isna().sum(), missing_readout_n=stage["T"].isna().sum(),
                 missing_eci_n=stage[ECI].isna().sum(), missing_ccr_n=stage.ccr_mean.isna().sum(),
                 start_ties_n=stage.start_anchored_tie.eq(True).sum(), end_ties_n=stage.end_anchored_tie.eq(True).sum(),
                 start_correct_n=stage.I.sum(), end_correct_n=stage["T"].sum(), strict_correct_n=stage.F.sum(),
                 missing_prefix64_n=stage.prefix_64_ccr_mean.isna().sum(),
                 excluded_start_correct_n=stage.loc[stage[ECI].isna(), "I"].sum(),
                 excluded_start_known_n=stage.loc[stage[ECI].isna(), "I"].count(),
                 **{name: int(stage[name].sum()) for name in
                    ("gold_floor_full_n", "gold_floor_blocked_n", "gold_nonzero_floor_n")})
    for name, column in (("parse_status_counts", "parse_status"), ("missing_curve_status_counts", "curve_status")):
        scope = stage if column == "parse_status" else stage.loc[~stage.curve_valid]
        audit[name] = json.dumps(scope[column].value_counts().to_dict(), sort_keys=True)
    return stage, audit


def behavior(frame, endpoint):
    start, final, gold = frame.start_anchored, frame[endpoint], frame.gold
    return np.select([final.isna() & (endpoint == "strict"), start.isna() | final.isna(),
                      start.eq(gold) & final.eq(gold), final.eq(gold), start.eq(gold), start.eq(final)],
                     ["invalid", "missing_start", "retained_correct", "corrected", "harmed", "kept_original_error"],
                     default="switched_error")


def compare(a, b):
    """One row per question. The direction is source a to destination b."""
    out = {"case_id": a.case_id, "gold": a.gold}
    fields = (ECI, Q, "start_anchored", "end_anchored", "strict", "strict_status", "I", "T", "F",
              "strict_behavior", "readout_behavior", "start_anchored_tie", "end_anchored_tie",
              "anchored_end_eci", "original_strict_eci", *CONTINUOUS)
    for label, frame in (("from", a), ("to", b)):
        out.update({f"{label}_{col}": frame[col] for col in fields})
    for name in (*CONTINUOUS, "I", "T", "F"):
        out[f"delta_{name}"] = b[name] - a[name]
    joint = a[["I", "T"]].notna().all(axis=1) & b[["I", "T"]].notna().all(axis=1)
    for name, final in (("r", "T"), ("h", "T"), ("strict_r", "F"), ("strict_h", "F")):
        correction = name.endswith("r")
        trend = ((b.I == int(not correction)) & (b[final] == int(correction))).astype(int)
        trend -= ((a.I == int(not correction)) & (a[final] == int(correction))).astype(int)
        out[f"delta_{name}"] = trend.where(joint)
    out["delta_F_minus_T"] = out["delta_F"] - out["delta_T"]
    for name, col in (("eci_path", ECI), ("end_eci_path", "anchored_end_eci"),
                      ("original_eci_path", "original_strict_eci"), ("initial_path", "I"),
                      ("strict_accuracy_path", "F"), ("readout_accuracy_path", "T")):
        flags = [f[col].map({0: "0", 1: "1"}).fillna("missing") for f in (a, b)]
        out[name] = flags[0] + "->" + flags[1]
    out["delta_F_and_ECI"] = ((b.F.eq(1) & b[ECI].eq(1)).astype(int) -
                             (a.F.eq(1) & a[ECI].eq(1)).astype(int))
    out["quadrant_path"] = a[Q] + "->" + b[Q]
    out["strict_state_path"] = a.strict_status + "->" + b.strict_status
    for name, field in (("start_label_changed", "start_anchored"), ("strict_label_changed", "strict")):
        known = a[field].notna() & b[field].notna()
        out[name] = a[field].ne(b[field]).astype(float).where(known)
    out["behavior_changed"] = a.strict_behavior.ne(b.strict_behavior).astype(float).where(
        a.strict.notna() & b.strict.notna() & a.I.notna() & b.I.notna())
    for label, frame in (("from", a), ("to", b)):
        out[f"{label}_gold_support_sign"] = np.sign(frame.delta_gold_mean)
    result = pd.DataFrame(out)
    assert np.array_equal(result.delta_T[joint], (result.delta_I + result.delta_r - result.delta_h)[joint])
    assert np.array_equal(result.delta_F[joint],
                          (result.delta_I + result.delta_strict_r - result.delta_strict_h)[joint])
    return result


def decomposition(tables, tag, boot, pair, panels=None):
    all_items = np.ones(len(pair), dtype=bool)
    valid = pair.delta_T.notna().to_numpy() & pair.delta_I.notna().to_numpy()
    f = pair.delta_F.to_numpy()
    terms = {name: pair[f"delta_{name}"].to_numpy() for name in
             ("I", "T", "F", "r", "h", "strict_r", "strict_h", "F_minus_T")}
    terms["F_and_ECI"] = pair.delta_F_and_ECI.to_numpy()
    terms["minus_h"] = -terms.pop("h")
    terms["minus_strict_h"] = -terms.pop("strict_h")
    state = pair.strict_state_path.to_numpy()
    ledger = {key: (state == path).astype(int) * sign for key, path, sign in (
        ("legal_gain", "legal_wrong->correct", 1), ("invalid_gain", "invalid->correct", 1),
        ("legal_loss", "correct->legal_wrong", -1), ("invalid_loss", "correct->invalid", -1))}
    assert np.array_equal(sum(ledger.values()), f)
    ledger["F"] = f
    ledger["F_and_ECI"] = pair.delta_F_and_ECI.to_numpy()
    panels = {"all": all_items, **(panels or {})}
    for scope, selected in panels.items():
        for denominator, available, components in (
            ("strict_full", all_items, ledger), ("paired_curves", valid, terms),
            ("excluded_curves_strict", ~valid, ledger),
        ):
            parent = selected & available
            paths = ["all", *(f"{a}->{b}" for a, b in product(FLAGS, repeat=2))] if scope == "all" else ["all"]
            for path in paths:
                mask = parent if path == "all" else parent & pair.eci_path.eq(path).to_numpy()
                row = dict(**tag, scope=scope, denominator=denominator, eci_path=path,
                           **cohort(boot, mask, selected), analysis_n=int(parent.sum()),
                           analysis_cases=n_cases(boot, parent), excluded_n=int((selected & ~available).sum()),
                           full_test_n=len(pair))
                for name, values in components.items():
                    row[f"{name}_net_n"] = int(values[mask].sum())
                scaled = {f"{name}_pp": 100 * values for name, values in components.items()}
                row.update(stats(boot, scaled, mask))
                row.update(stats(boot, {f"{name}_contribution_pp": vals for name, vals in scaled.items()}, mask, parent))
                if scope != "all":
                    row.update(stats(boot, {"F_test_contribution_pp": 100 * f}, mask, all_items))
                tables["accuracy_decomposition"].append(row)


def transition_details(tables, tag, boot, pair):
    all_items = np.ones(len(pair), dtype=bool)
    strict_change = pair.delta_F.to_numpy()
    ledger = pair.strict_state_path
    paths = [f"{a}->{b}" for a, b in product(FLAGS, repeat=2)]
    for protocol, column in ((ECI, "eci_path"), ("anchored_end_eci", "end_eci_path"),
                             ("original_strict_eci", "original_eci_path"),
                             ("anchored_strict_no_ties", "eci_path")):
        eligible = all_items
        if protocol.endswith("no_ties"):
            eligible = ~pair.from_start_anchored_tie.eq(True).to_numpy() & ~pair.to_start_anchored_tie.eq(True).to_numpy()
        for path in paths:
            mask = eligible & pair[column].eq(path).to_numpy()
            valid_path = path in ("0->0", "0->1", "1->0", "1->1")
            source = eligible & pair[column].str.startswith(path.split("->")[0] + "->").to_numpy()
            paired = eligible & ~pair[column].str.contains("missing").to_numpy()
            observed = source & paired
            row = dict(**tag, protocol=protocol, eci_path=path, **cohort(boot, mask, eligible),
                       source_n=int(source.sum()), paired_eci_n=int(paired.sum()),
                       source_valid_destination_n=int(observed.sum()),
                       gained_n=int((strict_change[mask] == 1).sum()), lost_n=int((strict_change[mask] == -1).sum()))
            row.update(stats(boot, {"path_share": mask, "strict_test_contribution_pp": strict_change * 100}, mask, all_items))
            row.update(stats(boot, {"rate_from_source": mask}, mask, source))
            if valid_path:
                row.update(stats(boot, {"rate_from_valid_source": mask}, mask, observed))
            for name in ("start_label_changed", "strict_label_changed", "behavior_changed"):
                vals = pair[name].to_numpy()
                usable = mask & np.isfinite(vals)
                row[f"{name}_n"] = int(vals[usable].sum())
                row[f"{name}_denominator_n"] = int(usable.sum())
                row.update(stats(boot, {f"{name}_rate": vals}, usable))
            for name in ("initial_path", "strict_accuracy_path", "readout_accuracy_path"):
                for change in ("0->0", "0->1", "1->0", "1->1"):
                    row[f"{name}_{change}_n"] = int((mask & pair[name].eq(change).to_numpy()).sum())
            for state in ("legal_wrong->correct", "invalid->correct", "correct->legal_wrong", "correct->invalid"):
                row[f"{state}_n"] = int((mask & ledger.eq(state).to_numpy()).sum())
            tables["eci_transitions"].append(row)
    for (path, before, after), subset in pair.groupby(["eci_path", "from_strict_behavior", "to_strict_behavior"]):
        mask = pair.index.isin(subset.index)
        row = dict(**tag, eci_path=path, behavior_from=before, behavior_to=after, **cohort(boot, mask),
                   net_strict_n=int(strict_change[mask].sum()), initial_gain_n=int(subset.initial_path.eq("0->1").sum()),
                   initial_loss_n=int(subset.initial_path.eq("1->0").sum()),
                   same_start_n=int(subset.start_label_changed.eq(0).sum()),
                   same_final_n=int(subset.strict_label_changed.eq(0).sum()))
        cell = pair.eci_path.eq(path).to_numpy()
        row.update(stats(boot, {"share_within_eci_path": mask}, mask, cell))
        row.update(stats(boot, {"F_test_contribution_pp": 100 * strict_change}, mask, all_items))
        tables["behavior_transitions"].append(row)


def rates(tables, tag, boot, frames):
    base = frames["base"]
    starts = {m: f.I.to_numpy() for m, f in frames.items()}
    common_start = np.logical_and.reduce([np.isfinite(v) for v in starts.values()])
    all_items = np.ones(len(base), dtype=bool)
    for endpoint, event in product(("T", "F"), ("correction", "harm")):
        initial = int(event == "harm")
        scores = {m: f[endpoint].to_numpy() for m, f in frames.items()}
        common_end = np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
        eligible = {m: np.isfinite(scores[m]) for m in frames}
        fixed = starts["base"] == initial
        shared = np.logical_and.reduce([v == initial for v in starts.values()])
        events = {m: (v == 1 - initial).astype(int) for m, v in scores.items()}
        for scope in ("own_initial", "own_initial_common_available", "fixed_base_initial",
                      "fixed_base_initial_common_available", "common_initial"):
            start_mask = {m: (starts[m] == initial if scope.startswith("own") else
                              shared if scope == "common_initial" else fixed) for m in frames}
            masks = {m: start_mask[m] & (common_end & common_start if "available" in scope else
                                        common_end if scope == "common_initial" else eligible[m]) for m in frames}
            for method, mask in masks.items():
                f = frames[method]
                final_label = f.end_anchored if endpoint == "T" else f.strict
                same = final_label.eq(base.start_anchored).to_numpy()
                wrong = final_label.notna().to_numpy() & (scores[method] == 0)
                old_error = mask & (starts["base"] == 0)
                eci_known = mask & f[ECI].notna().to_numpy()
                row = dict(**tag, scope=scope, endpoint=endpoint, event=event, method=method,
                           **cohort(boot, mask, start_mask[method]), total_test_n=len(base),
                           start_missing_n=int((~np.isfinite(starts[method])).sum()),
                           events_n=int(events[method][mask].sum()), strict_invalid_n=int(f.strict.isna()[mask].sum()),
                           base_error_reference_n=int(old_error.sum()), eci_n=int(eci_known.sum()),
                           base_original_error_same_n=int((old_error & wrong & same).sum()),
                           base_original_error_switched_n=int((old_error & wrong & ~same).sum()))
                row.update(stats(boot, {"rate": events[method]}, mask))
                row.update(stats(boot, {"own_eci_rate": f[ECI].to_numpy()}, eci_known))
                tables["revision_rates"].append(row)
            for a, b in ((m, "base") for m in frames if m != "base"):
                rate_contrast(tables, tag, boot, scope, endpoint, event, masks, events, a, b, all_items)
            if "sft" in frames and "grpo" in frames:
                rate_contrast(tables, tag, boot, scope, endpoint, event, masks, events, "sft", "grpo", all_items)


def rate_contrast(tables, tag, boot, scope, endpoint, event, masks, events, a, b, all_items):
    ma, mb = masks[a], masks[b]
    totals = boot.totals(ma, mb, ma & events[a].astype(bool), mb & events[b].astype(bool))
    draws = np.full(REPS, np.nan)
    if min(n_cases(boot, ma), n_cases(boot, mb)) >= MIN_CASES:
        draws = 100 * (sampled_ratio(totals[2], totals[0]) - sampled_ratio(totals[3], totals[1]))
    point = 100 * (divide(events[a][ma].sum(), ma.sum()) - divide(events[b][mb].sum(), mb.sum()))
    tables["revision_rate_contrasts"].append(dict(
        **tag, scope=scope, endpoint=endpoint, event=event, method_a=a, method_b=b,
        a_n=int(ma.sum()), b_n=int(mb.sum()), a_cases=n_cases(boot, ma), b_cases=n_cases(boot, mb),
        paired_intersection_n=int((ma & mb).sum()), total_test_n=int(all_items.sum()),
        a_event_n=int(events[a][ma].sum()), b_event_n=int(events[b][mb].sum()),
        difference_pp=point, **summarize(draws, "difference_pp")))


def fixed_coordinates(tables, tag, boot, frames):
    base = frames["base"]
    jointly_valid = np.logical_and.reduce([f[[ECI, "ccr_mean", "delta_gold_mean"]].notna().all(axis=1)
                                          for f in frames.values()])
    for initial in (0, 1):
        eligible = base.I.eq(initial).to_numpy()
        mask = eligible & jointly_valid
        for method, frame in frames.items():
            columns = {"eci_rate": frame[ECI], "strict_accuracy": frame.F, "readout_accuracy": frame["T"],
                       **{col: frame[col] for col in ("ccr_mean", "ccr_auc", "delta_gold_mean",
                                                     "delta_gold_mean_80", "reasoning_tokens")}}
            tables["base_initial_coordinates"].append(dict(
                **tag, method=method, base_initial=initial, **cohort(boot, mask, eligible),
                **stats(boot, columns, mask)))


def continuous_groups(tables, tag, boot, pair):
    columns = {f"change_{name}": pair[f"delta_{name}"].to_numpy() for name in CONTINUOUS}
    columns.update({f"{side}_support": pair[f"{side}_delta_gold_mean"].to_numpy() for side in ("from", "to")})
    for path in ("all", *(f"{a}->{b}" for a, b in product(FLAGS, repeat=2))):
        for state in ("all", "0->0", "0->1", "1->0", "1->1"):
            mask = np.ones(len(pair), dtype=bool)
            if path != "all":
                mask &= pair.eci_path.eq(path).to_numpy()
            if state != "all":
                mask &= pair.strict_accuracy_path.eq(state).to_numpy()
            if not mask.any():
                continue
            row = dict(**tag, eci_path=path, strict_accuracy_path=state, **cohort(boot, mask))
            for name, values in columns.items():
                valid = mask & np.isfinite(values)
                row[f"{name}_n"] = int(valid.sum())
                row[f"{name}_cases"] = n_cases(boot, valid)
                row[f"{name}_median"] = np.median(values[valid]) if valid.any() else np.nan
            # Reuse the same case weight totals when metrics have identical availability.
            by_mask = defaultdict(dict)
            for name, values in columns.items():
                by_mask[(mask & np.isfinite(values)).tobytes()][name] = values
            for bits, fields in by_mask.items():
                row.update(stats(boot, fields, np.frombuffer(bits, dtype=bool)))
            delta = columns["change_ccr_mean"]
            for name, values in (("ccr_rise", delta), ("gold_support_rise", columns["change_delta_gold_mean"]),
                                 ("destination_gold_positive", columns["to_support"])):
                known = mask & np.isfinite(values)
                row.update(stats(boot, {f"{name}_rate": values > 0}, known))
            tables["joint_paths"].append(row)
    # Sign counts show direction combinations without thresholding the main continuous analysis.
    signs = pair.assign(ccr_direction=np.sign(pair.delta_ccr_mean).fillna(9),
                        support_direction=np.sign(pair.delta_delta_gold_mean).fillna(9))
    fields = ["eci_path", "initial_path", "strict_accuracy_path", "readout_accuracy_path",
              "ccr_direction", "support_direction", "to_gold_support_sign"]
    for names, cells in signs.groupby(fields, dropna=False):
        tables["joint_sign_counts"].append(dict(**tag, **dict(zip(fields, names)), n=len(cells),
                                               n_cases=cells.case_id.nunique()))


def slope(boot, x, y, extra, mask):
    """Case-multiplicity weighted OLS with the same design in each draw."""
    cols = [x[mask], *(v[mask] for v in extra)]
    response = y[mask]
    draws = np.full(REPS, np.nan)
    cases = n_cases(boot, mask)
    if len(response) < 2 or np.ptp(cols[0]) < 1e-10:
        return np.nan, draws, 0, 0
    included = [v for v in cols[1:] if np.ptp(v) >= 1e-10]
    design = np.column_stack([np.ones(len(response)), cols[0] - cols[0].mean(),
                             *((v - v.mean()) / v.std() for v in included)])
    rank = np.linalg.matrix_rank(design)
    p = design.shape[1]
    if rank < p or len(response) <= p:
        return np.nan, draws, rank, p
    point = np.linalg.lstsq(design, response, rcond=None)[0][1]
    if cases >= MIN_CASES and cases > p:
        xx = (design[:, :, None] * design[:, None, :]).reshape(-1, p * p)
        xy = design * response[:, None]
        sums = boot.totals(*xx.T, *xy.T, indices=np.flatnonzero(mask)).T
        matrices, vectors = sums[:, :p * p].reshape(-1, p, p), sums[:, p * p:]
        eigenvalues = np.linalg.eigvalsh(matrices)
        ok = eigenvalues[:, 0] > eigenvalues[:, -1] * 1e-12
        draws[ok] = np.linalg.solve(matrices[ok], vectors[ok, :, None])[:, 1, 0]
    return point, draws, rank, p


def association_specs(pair, source, destination):
    b_len, t_len = (f.reasoning_tokens.to_numpy(dtype=float) for f in (source, destination))
    log_base = np.log(np.where(b_len > 0, b_len, np.nan))
    log_ratio = np.log(np.where(t_len > 0, t_len, np.nan)) - log_base
    mean = pair.delta_ccr_mean.to_numpy() / .1
    auc = pair.delta_ccr_auc.to_numpy() / 10
    early = pair.delta_ccr_mean_80.to_numpy() / .1
    same = pair.delta_prefix_64_ccr_mean.to_numpy() / .1
    control = [source.ccr_mean.to_numpy(), log_base, log_ratio, source.start_margin.to_numpy()]
    early_support = pair.delta_delta_gold_mean_80.to_numpy()
    tie_free = ~source.start_anchored_tie.eq(True).to_numpy() & ~destination.start_anchored_tie.eq(True).to_numpy()
    comparable64 = np.isfinite(same)
    return {
        "mean": (mean, [], np.isfinite(mean)),
        "mean_no_start_ties": (mean, [], np.isfinite(mean) & tie_free),
        "auc": (auc, [], np.isfinite(auc)),
        "mean_length_adjusted": (mean, control, np.isfinite(mean)),
        "mean_length_ratio_0.8_1.2": (mean, [], np.isfinite(mean) & (t_len >= .8 * b_len) & (t_len <= 1.2 * b_len)),
        "mean_first_80pct": (early, [], np.isfinite(early)),
        "mean_on_equal64_subset": (mean, [], comparable64),
        "mean_first_64_tokens": (same, [], comparable64),
        "mean_length_and_early_support_adjusted": (mean, [*control, early_support], np.isfinite(mean)),
    }


def association_outcomes(source, destination):
    frames = {"from": source, "to": destination}
    for origin, origin_side, end, end_side in (
        ("training_strict", "from", "F", "to"), ("training_readout", "from", "T", "to"),
        ("fixed_initial_strict", "from", "F", "to"), ("fixed_initial_readout", "from", "T", "to"),
        ("within_strict", "to", "F", "to"), ("within_readout", "to", "T", "to"),
    ):
        field = end if origin.startswith("training") else "I"
        start = frames[origin_side][field].to_numpy()
        finish = frames[end_side][end].to_numpy()
        for event in ("correction", "harm"):
            initial = int(event == "harm")
            yield origin, event, (finish == 1 - initial).astype(float) * 100, (
                start == initial), np.isfinite(finish)
    for metric in ("delta_gold_mean", "delta_gold_mean_80", "prefix_64_gold_mean"):
        x = (destination[metric] - source[metric]).to_numpy()
        for start in ("all", "base_initial_wrong", "base_initial_correct"):
            selected = np.ones(len(source), dtype=bool) if start == "all" else source.I.eq(
                int(start == "base_initial_correct")).to_numpy()
            yield f"support_change_{metric}", start, x, selected, np.isfinite(x)


def associations(tables, tag, boot, pair, source, destination, method_comparison=None):
    specs = association_specs(pair, source, destination)
    for origin, event, y, eligible, known in association_outcomes(source, destination):
        for spec, (x, controls, available) in specs.items():
            if origin.startswith("support_change"):
                if spec == "mean_length_and_early_support_adjusted":
                    continue
                if origin.endswith("mean_80") and spec != "mean_first_80pct":
                    continue
                if origin.endswith("64_gold_mean") and spec != "mean_first_64_tokens":
                    continue
                if origin == "support_change_delta_gold_mean" and spec in ("mean_first_80pct", "mean_first_64_tokens"):
                    continue
            mask = eligible & known & available & np.isfinite(np.column_stack([x, *controls])).all(axis=1)
            point, draws, rank, params = slope(boot, x, y, controls, mask)
            tables["continuous_associations"].append(dict(
                **tag, origin=origin, outcome=event, specification=spec, **cohort(boot, mask, eligible),
                outcome_available_n=int((eligible & known).sum()), missing_n=int((eligible & ~mask).sum()),
                events_n=int((y[mask] > 0).sum()) if not origin.startswith("support_change") else np.nan,
                x_sd=x[mask].std() if mask.any() else np.nan, rank=rank, parameters=params,
                slope=point, **summarize(draws, "slope")))
    if method_comparison is None:
        return
    # Direct paired contrast of method-specific slopes on the same fixed source cohort.
    a_pair, a = method_comparison
    a_specs = association_specs(a_pair, source, a)
    a_results = {(origin, event): (y, known) for origin, event, y, _, known in association_outcomes(source, a)}
    for origin, event, y, eligible, known in association_outcomes(source, destination):
        if origin not in ("training_strict", "fixed_initial_readout"):
            continue
        y_a, known_a = a_results[origin, event]
        for spec in ("mean", "mean_length_adjusted", "mean_first_80pct", "mean_first_64_tokens"):
            x, controls, valid = specs[spec]
            xa, ca, va = a_specs[spec]
            mask = eligible & known & known_a & valid & va & np.isfinite(
                np.column_stack([x, xa, *controls, *ca])).all(axis=1)
            p, ds, _, _ = slope(boot, x, y, controls, mask)
            pa, da, _, _ = slope(boot, xa, y_a, ca, mask)
            tables["paired_slope_contrasts"].append(dict(
                **tag, origin=origin, outcome=event, specification=spec, **cohort(boot, mask, eligible),
                method_a="sft", method_b="grpo", sft_slope=pa, grpo_slope=p, slope_difference=pa - p,
                **summarize(da - ds, "slope_difference")))


def landmark_masks(task, frames):
    b, s, g = (frames[m] for m in PRIMARY)
    bq4 = b[Q].eq("Q4").to_numpy()
    if task == ("slja", "9b"):
        split = bq4 & s[Q].eq("Q2").to_numpy() & g[Q].eq("Q4").to_numpy()
        s_moves = bq4 & s[Q].eq("Q2").to_numpy()
        g_moves = bq4 & g[Q].eq("Q2").to_numpy()
        assert (bq4.sum(), s_moves.sum(), g_moves.sum(), split.sum()) == (385, 383, 42, 341)
        assert not (g_moves & ~s_moves).any()
        return dict(slja9_base_q4=bq4, slja9_sft_q2_grpo_q4=split)
    if task == ("lexeval", "4b"):
        s12 = b[Q].eq("Q1").to_numpy() & s[Q].eq("Q2").to_numpy()
        ds, dg = (f.F.to_numpy() - b.F.to_numpy() for f in (s, g))
        assert tuple((bq4 & (x == value)).sum() for x in (ds, dg) for value in (1, -1)) == (32, 14, 12, 6)
        assert tuple((s12 & (ds == value)).sum() for value in (1, -1)) == (20, 8)
        return dict(lex4_base_q4=bq4, lex4_sft_q1_to_q2=s12)
    if task == ("lexeval", "9b"):
        g44 = bq4 & g[Q].eq("Q4").to_numpy()
        repaired = g44 & b.strict_status.eq("legal_wrong").to_numpy() & g.F.eq(1).to_numpy()
        assert (g44.sum(), repaired.sum(), s.F.sum(), g.F.sum()) == (278, 19, 676, 676)
        return dict(lex9_grpo_q4_to_q4=g44, lex9_grpo_q4_repaired=repaired,
                    lex9_all=np.ones(len(b), dtype=bool),
                    lex9_sft_only_correct=s.F.gt(g.F).to_numpy(), lex9_grpo_only_correct=g.F.gt(s.F).to_numpy())
    return {}


def single_behaviors(tables, tag, boot, frame, base):
    for endpoint, field, eci_field in (("strict", "strict_behavior", ECI),
                                       ("readout", "readout_behavior", "anchored_end_eci")):
        states = frame[field].to_numpy()
        e = frame[eci_field].to_numpy()
        eligible = frame.I.eq(0).to_numpy() & frame.start_anchored_tie.eq(False).to_numpy()
        for scope, universe in (("all", np.ones(len(frame), dtype=bool)),
                                ("own_initial_wrong_unique", eligible),
                                ("fixed_base_initial_wrong", base.I.eq(0).to_numpy())):
            for state, flag in product(BEHAVIORS, FLAGS):
                flagged = ~np.isfinite(e) if flag == "missing" else e == int(flag)
                mask = universe & flagged & (states == state)
                if not mask.any():
                    continue
                row = dict(**tag, endpoint=endpoint, scope=scope, behavior=state, eci=flag,
                           **cohort(boot, mask, universe), **stats(boot, {"share": mask}, mask, universe))
                for name in ("ccr_mean", "ccr_auc", "delta_gold_mean", "delta_gold_mean_80", "start_margin"):
                    vals = frame[name].to_numpy()
                    valid = mask & np.isfinite(vals)
                    row[f"{name}_n"] = int(valid.sum())
                    row.update(stats(boot, {name: vals}, valid))
                tables["inference_behaviors"].append(row)


def landmarks(tables, tag, boot, frames, pairs, masks):
    base = frames["base"]
    for name, eligible in masks.items():
        assert name in LANDMARKS
        for method, stage in frames.items():
            row = dict(**tag, landmark=name, method=method, **cohort(boot, eligible),
                       strict_correct_n=int(stage.F[eligible].sum()),
                       strict_gained_n=int((eligible & stage.F.gt(base.F).to_numpy()).sum()),
                       strict_lost_n=int((eligible & stage.F.lt(base.F).to_numpy()).sum()),
                       base_to_initial_gain_n=int((eligible & base.I.eq(0).to_numpy() & stage.I.eq(1).to_numpy()).sum()),
                       base_to_initial_loss_n=int((eligible & base.I.eq(1).to_numpy() & stage.I.eq(0).to_numpy()).sum()))
            b_len = base.reasoning_tokens.to_numpy()
            common_ccr = eligible & base.ccr_mean.notna().to_numpy() & stage.ccr_mean.notna().to_numpy()
            at_base_length = stage.ccr_mean.to_numpy() * b_len > base.ccr_auc_threshold.to_numpy()
            row.update(base_frozen_length_above_auc_threshold_n=int((common_ccr & at_base_length).sum()),
                       base_frozen_length_denominator_n=int(common_ccr.sum()),
                       above_auc_threshold_n=int((common_ccr & stage.ccr_auc.gt(base.ccr_auc_threshold).to_numpy()).sum()),
                       both_I_T_F_correct_n=int((eligible & stage.I.eq(1).to_numpy() &
                                                stage["T"].eq(1).to_numpy() & stage.F.eq(1).to_numpy()).sum()))
            row.update({f"{k}_n": int(stage.strict_behavior[eligible].eq(k).sum()) for k in BEHAVIORS})
            for field in ("I", "T", "F", ECI, *CONTINUOUS):
                values = stage[field].to_numpy()
                mask = eligible & np.isfinite(values)
                row[f"{field}_n"] = int(mask.sum())
                row.update(stats(boot, {field: values}, mask))
            tables["landmark_checkpoints"].append(row)
        for (before, after), pair in pairs.items():
            basic = dict(**tag, landmark=name, method_from=before, method_to=after)
            cols = ["initial_path", "strict_accuracy_path", "readout_accuracy_path", "eci_path", "quadrant_path",
                    "from_strict_behavior", "to_strict_behavior"]
            for key, group in pair.loc[eligible].groupby(cols):
                mask = pair.index.isin(group.index)
                tables["landmark_trajectories"].append(dict(
                    **basic, **dict(zip(cols, key)), **cohort(boot, mask, eligible),
                    **stats(boot, {"share": mask}, mask, eligible)))
            for path in ("all", "0->0", "0->1", "1->0", "1->1"):
                selected = eligible if path == "all" else eligible & pair.strict_accuracy_path.eq(path).to_numpy()
                row = dict(**basic, strict_accuracy_path=path, **cohort(boot, selected, eligible))
                for field in CONTINUOUS:
                    values = pair[f"delta_{field}"].to_numpy()
                    mask = selected & np.isfinite(values)
                    row[f"delta_{field}_n"] = int(mask.sum())
                    row.update(stats(boot, {f"delta_{field}": values}, mask))
                    row[f"delta_{field}_positive_n"] = int((values[mask] > 0).sum())
                tables["landmark_changes"].append(row)


def validate_history(history, parse_history, key, pair):
    scope = history.loc[key]
    valid = pair.delta_I.notna() & pair.delta_T.notna()
    for protocol, mask, end in (("strict_full", np.ones(len(pair), dtype=bool), "F"),
                                ("strict_curve_anchored", valid, "F"),
                                ("readout_curve_anchored", valid, "T")):
        row = scope.loc[protocol]
        a, b = (pair[f"{side}_{end}"][mask] for side in ("from", "to"))
        actual = [len(a), a.sum(), b.sum(), b.gt(a).sum(), b.lt(a).sum()]
        expected = [row.n, row.base_final_correct_n, row.trained_final_correct_n, row.gained_n, row.lost_n]
        assert actual == expected, (key, protocol, actual, expected)
        if protocol == "strict_curve_anchored":
            assert pair.delta_F_and_ECI[mask].sum() == (
                row.k01_n - row.k10_n + row.g1_n - row.h1_n + row.eci_unclassified_net_n)
        if protocol != "strict_full":
            assert [pair.from_I[mask].sum(), pair.to_I[mask].sum()] == [
                row.base_early_correct_n, row.trained_early_correct_n]
            for side, prefix in (("from", "base"), ("to", "trained")):
                init, endpoint = pair[f"{side}_I"][mask], pair[f"{side}_{end}"][mask]
                assert [(endpoint > init).sum(), (endpoint < init).sum()] == [
                    row[f"{prefix}_p01_n"], row[f"{prefix}_p10_n"]]
    observed = pair.strict_state_path.value_counts()
    for row in parse_history.loc[key].itertuples():
        assert observed.get(f"{row.base_status}->{row.trained_status}", 0) == row.n


def run(output, archive_root):
    questions = pd.read_csv(SOURCE)
    history = pd.read_csv(P0 / "p02_decomposition.csv").set_index([*KEYS, "protocol"]).sort_index()
    parse_history = pd.read_csv(P0 / "p01_parse_transitions.csv").query("protocol == 'strict'").set_index(KEYS).sort_index()
    assert len(questions) == 32000 and set(questions.groupby(KEYS).groups) == set(STAGES)
    tables = defaultdict(list)
    supplements = defaultdict(list)
    checkpoint_questions, paired_questions = defaultdict(list), defaultdict(list)
    audit_rows = []
    for task, group in questions.groupby(KEYS[:2]):
        tag = dict(zip(KEYS[:2], task))
        print(f"{task}: verify cached measurements and probability curves", flush=True)
        stages = {}
        for (method, step), frame in group.groupby(KEYS[2:]):
            saved = frame.set_index("question_id").sort_index()
            assert len(saved) == 800 and saved.index.is_unique
            stages[method, step], audit = raw_extras((*task, method, step), saved, archive_root)
            audit_rows.append(audit)
        base = stages["base", 0]
        ids = base[["case_id", "gold", "candidate_order"]]
        assert ids.notna().all().all()
        for stage in stages.values():
            assert stage[ids.columns].equals(ids)
        boot = CaseBootstrap(base.case_id.to_numpy(), REPS, SEED)
        boot.weights = np.asfortranarray(boot.weights)
        terminal = {m: stages[m, 0 if m == "base" else 100] for m in PRIMARY}
        masks = landmark_masks(task, terminal)
        for (method, step), stage in stages.items():
            kind = "dpo" if method == "dpo" else "primary"
            dest = supplements if kind == "dpo" else tables
            single_behaviors(dest, dict(**tag, method=method, milestone=step), boot, stage, base)
            selected = stage.drop(columns=[name for name in stage if name.startswith("delta_base_")])
            checkpoint_questions[kind].append(selected.assign(**masks).reset_index())
        for step in CHECKPOINTS:
            print(f"{task}: paired statistics at {step}%", flush=True)
            frames = {m: stages[m, 0 if m == "base" else step] for m in PRIMARY}
            ms_tag = dict(**tag, milestone=step)
            rates(tables, ms_tag, boot, frames)
            rates(supplements, ms_tag, boot, {"base": base, "dpo": stages["dpo", step]})
            fixed_coordinates(tables, ms_tag, boot, frames)
            fixed_coordinates(supplements, ms_tag, boot, {"base": base, "dpo": stages["dpo", step]})
            primary_pairs = {}
            comparisons = [(("base", 0), (m, step), "base_to_checkpoint") for m in ("sft", "grpo", "dpo")]
            comparisons += [(("grpo", step), ("sft", step), "grpo_to_sft")]
            if step != 25:
                previous = 25 if step == 50 else 50
                comparisons += [((m, previous), (m, step), "adjacent_checkpoint") for m in ("sft", "grpo", "dpo")]
            for (m0, k0), (m1, k1), kind in comparisons:
                a, b = stages[m0, k0], stages[m1, k1]
                dpo = m1 == "dpo"
                dest = supplements if dpo else tables
                comp = dict(**tag, comparison=kind, method_from=m0, step_from=k0, method_to=m1, step_to=k1)
                pair = compare(a, b)
                if kind == "base_to_checkpoint":
                    validate_history(history, parse_history, (*task, m1, k1), pair)
                chosen = masks if step == 100 and kind != "adjacent_checkpoint" and not dpo else {}
                decomposition(dest, comp, boot, pair, chosen)
                transition_details(dest, comp, boot, pair)
                continuous_groups(dest, comp, boot, pair)
                if kind == "base_to_checkpoint":
                    method_comparison = (primary_pairs["base", "sft"], frames["sft"]) if m1 == "grpo" else None
                    associations(dest, comp, boot, pair, a, b, method_comparison)
                if kind != "adjacent_checkpoint" and not dpo:
                    primary_pairs[m0, m1] = pair
                paired_questions["dpo" if dpo else "primary"].append(pair.assign(**comp, **chosen).reset_index())
            landmarks(tables, ms_tag, boot, frames, primary_pairs, masks)
    output.mkdir(parents=True, exist_ok=False)
    supplement_dir = output / "dpo"
    supplement_dir.mkdir()
    for kind, dest, group in (("primary", output, tables), ("dpo", supplement_dir, supplements)):
        data = {name: pd.DataFrame(rows) for name, rows in group.items()}
        data["question_level_results"] = pd.concat(checkpoint_questions[kind], ignore_index=True)
        data["question_level_pairs"] = pd.concat(paired_questions[kind], ignore_index=True)
        audit = pd.DataFrame(audit_rows)
        data["input_audit"] = audit.loc[audit.method.ne("dpo") if kind == "primary" else audit.method.eq("dpo")]
        for name, frame in data.items():
            frame.to_csv(dest / f"{name}.csv", index=False, na_rep="NA", float_format="%.12g")
    from scripts.plot_p09_eci_ccr_joint import plot_all

    plot_all(output)
    print(f"Verified P0.1/P0.2 against all 36 Base/checkpoint pairs. Wrote results to {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists: {args.output}. Choose a fresh --output directory.")
    with threadpool_limits(limits=1):
        run(args.output, args.archive_root)


if __name__ == "__main__":
    main()
