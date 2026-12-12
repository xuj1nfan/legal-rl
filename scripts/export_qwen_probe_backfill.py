"""Validate and export probe results for the DPO and GRPO summary directories."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest
from itertools import product
import json
from math import isclose
from pathlib import Path
import pickle

import numpy as np
from sklearn.metrics import f1_score

from legal_rl.common import parse, read_jsonl, validate_structure
from legal_rl.diagnose import NODES, PROBE_VERSION, layer_selection_split, node_prefixes
from legal_rl.models.config import checkpoint_source
from legal_rl.splits import question_id, question_keys, validate_disjoint
from scripts.run_qwen_probe_backfill import (
    DATASETS, MAX_NEW_TOKENS, METHODS, MILESTONES, MODELS, SEED, inputs, paths, same_question,
)


def require(condition, path, detail):
    if not condition:
        raise ValueError(f"{path}: {detail}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    temp = path.with_name(path.name + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if path.suffix == ".gz":
        handle = gzip.open(temp, "wt", encoding="utf-8", newline="")
    else:
        handle = temp.open("w", encoding="utf-8-sig", newline="")
    with handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(value, (dict, list)) else value for key, value in row.items()})
    temp.replace(path)


def register(sources, path, role, rows=None):
    with path.open("rb") as handle:
        sha256 = file_digest(handle, "sha256").hexdigest()
    sources[path] = dict(path=str(path), role=role, bytes=path.stat().st_size,
                         sha256=sha256, jsonl_rows=rows)


def collect_probe(context, tables, sources, checkpoint, folder, rollout_path, origin, questions, priors):
    invalid_path = folder / "probe-invalid.jsonl"
    fit_path = folder / "probe.pkl"
    rollouts = read_jsonl(rollout_path)
    invalid = read_jsonl(invalid_path)
    register(sources, rollout_path, "probe_rollouts", len(rollouts))
    register(sources, invalid_path, "probe_fit_exclusions", len(invalid))
    register(sources, fit_path, "fitted_linear_probe")
    register(sources, folder / "probe.log", "probe_fit_log")
    register(sources, checkpoint / "checkpoint.json", "evaluated_checkpoint")
    if origin != "shared_base":
        register(sources, checkpoint / "adapter_model.safetensors", "evaluated_adapter")
    with fit_path.open("rb") as handle:
        bundle = pickle.load(handle)
    base, adapter, model, resolved, kind = checkpoint_source(checkpoint, None, None)
    require((bundle["model"], bundle["adapter"], bundle["version"]) == (base, adapter, PROBE_VERSION),
            fit_path, "checkpoint or probe version mismatch")
    require(len(rollouts) == len(questions) == 400 and
            all(same_question(row, expected) for row, expected in zip(rollouts, questions)),
            rollout_path, "expected the complete original probe split in order")
    task = questions[0]["task_type"]
    labels = questions[0]["labels"]
    require(set(bundle["tasks"]) == {task} and bundle["tasks"][task]["labels"] == labels,
            fit_path, "task or label support mismatch")
    fit = bundle["tasks"][task]
    protocol = dict(model=model, checkpoint_adapter=adapter, rollout_temperature=0.0,
                    rollout_max_new_tokens=MAX_NEW_TOKENS, rollout_seed=SEED)
    if origin != "shared_base":
        protocol.update(checkpoint=resolved, checkpoint_kind=kind)
    reasons = {row["question_id"]: row["diagnostic_status"] for row in invalid}
    require(len(reasons) == len(invalid), invalid_path, "duplicate exclusions")
    included, formats = [], {}
    actual_exclusions = {}
    for row in rollouts:
        key = row["question_id"]
        require(all(row.get(field) == value for field, value in protocol.items()), rollout_path,
                f"checkpoint or generation settings mismatch for {key}")
        require(parse(row["completion"], labels)[1] == row["prediction"]
                and row["correct"] == (row["prediction"] == row["answer"]),
                rollout_path, f"strict label mismatch for {key}")
        formats[key] = validate_structure(row["completion"])
        try:
            node_prefixes("", row["completion"])
            if row["prediction"] not in labels:
                raise ValueError("Invalid prediction")
        except ValueError as error:
            actual_exclusions[key] = str(error)
        else:
            included.append(row)
    require(actual_exclusions == reasons, invalid_path, "exclusions differ from the fit rules")
    identifiers = {key for row in included for key in question_keys(row)}
    require(set(bundle["fit_ids"]) == identifiers, fit_path, "mismatched fit identifiers")
    train_gold = Counter(row["answer"] for row in priors)
    require(all(isclose(prob, train_gold[label] / len(priors)) for label, prob in fit["priors"].items()),
            fit_path, "mismatched training-pool priors")
    targets = np.array([row["prediction"] for row in included])
    groups = [question_id(row) for row in included]
    train, valid = layer_selection_split(targets, groups, task, seed=SEED)
    observed = sorted(set(targets))
    require(list(fit["observed_labels"]) == observed, fit_path, "mismatched fit label support")
    train_groups, valid_groups = ({groups[i] for i in indices} for indices in (train, valid))
    require(not train_groups & valid_groups, fit_path, "layer-selection split leaks case groups")
    validation = fit["layer_validation_accuracy"]
    selected = fit["layer"]
    val_n = len(valid)
    require(len(validation) == 32 and selected == int(np.argmax(validation))
            and all(isclose(value * val_n, round(value * val_n), abs_tol=1e-9) for value in validation),
            fit_path, "layer score or validation denominator mismatch")
    require(set(fit["probes"]) == set(NODES), fit_path, "missing probe nodes")
    for node in NODES:
        estimator = fit["probes"][node]
        require(estimator.classes_.tolist() == observed, fit_path, f"inconsistent labels for {node}")
        tables["probe_nodes"].append({**context, "node": node, "model_type": type(estimator).__name__,
                                      "C": estimator.C, "max_iter": estimator.max_iter, "solver": estimator.solver,
                                      "coef_rows": estimator.coef_.shape[0], "hidden_features": estimator.coef_.shape[1],
                                      "classes": observed, "n_iter": estimator.n_iter_.tolist()})
    partition = {included[i]["question_id"]: name for name, indices in
                 (("layer_train", train), ("layer_validation", valid)) for i in indices}
    for source_line, row in enumerate(rollouts, 1):
        key = row["question_id"]
        tables["probe_questions"].append({**context, "source_line": source_line, "question_id": key,
                                           "case_id": row["case_id"], "subset": row.get("meta", {}).get("subset"),
                                           "answer": row["answer"], "prediction": row["prediction"],
                                           "correct": row["correct"], "structure_valid": formats[key],
                                           "fit_included": key in partition, "layer_partition": partition.get(key),
                                           "exclusion_reason": reasons.get(key)})
    for index, accuracy in enumerate(validation):
        tables["probe_layers"].append({**context, "layer_index_0_based": index, "layer_1_based": index + 1,
                                        "selected": selected == index, "layer_validation_accuracy": accuracy,
                                        "validation_correct_n": round(accuracy * val_n), "validation_n": val_n})
    gold = Counter(row["answer"] for row in rollouts)
    predictions = Counter(row["prediction"] for row in rollouts)
    fit_predictions = Counter(targets)
    for label in labels:
        tables["probe_label_counts"].append({**context, "label": label, "gold_n": gold[label],
                                              "all_predictions_n": predictions[label],
                                              "fit_predictions_n": fit_predictions[label],
                                              "label_prior": fit["priors"][label],
                                              "observed_during_fit": label in observed})
    n = len(rollouts)
    correct = sum(row["correct"] for row in rollouts)
    tables["probe_fits"].append({
        **context, "task": task, "source_path": str(fit_path), "rollout_source_path": str(rollout_path),
        "generation_source": origin, "probe_format_version": bundle["version"], "probe_rollout_n": n,
        "correct_n": correct, "accuracy": correct / n, "macro_f1": f1_score(
            [row["answer"] for row in rollouts], [row["prediction"] or "" for row in rollouts],
            labels=labels, average="macro", zero_division=0),
        "structure_valid_n": sum(formats.values()), "legal_prediction_n": n - predictions[None],
        "fit_n": len(included), "invalid_n": len(invalid), "fit_share": len(included) / n,
        "invalid_reasons": dict(Counter(reasons.values())), "fit_case_groups": len(set(groups)),
        "fit_identifier_keys": len(identifiers), "layer_train_n": len(train), "layer_validation_n": val_n,
        "layer_train_case_groups": len(train_groups), "layer_validation_case_groups": len(valid_groups),
        "layer_index_0_based": selected, "layer_1_based": selected + 1, "layer_count": len(validation),
        "layer_validation_accuracy": validation[selected],
        "layer_validation_correct_n": round(validation[selected] * val_n), "observed_labels": observed,
        "missing_labels": fit["missing_labels"], "observed_label_counts": dict(fit_predictions),
        "train_label_priors": fit["priors"],
    })


def behavior_rows(method, sources):
    for dataset, model in product(DATASETS, MODELS):
        run = Path("runs") / f"qwen-{method}" / dataset
        source = run / "evaluation" / model / "checkpoint-100" / "migration.jsonl"
        summary = [row for row in read_jsonl(source) if row["record_type"] == "summary"]
        require(len(summary) == 1 and summary[0]["behavior"] == [], source,
                "expected an empty behavior summary")
        register(sources, source, "behavior_entries_audit")
        for metric, status in (
            ("C/E/Q", "reviewed slot interventions required"),
            ("legal_condition_response", "verified case pairs required"),
            ("irrelevant_perturbation_consistency", "verified case pairs required"),
        ):
            yield dict(dataset=DATASETS[dataset], model=f"Qwen3.5-{model.upper()}", metric=metric,
                       pipeline_status=status, summary_entries=0, source_path=str(source))


def training_length_rows(method, sources):
    from transformers import AutoTokenizer

    from legal_rl.post_train import encode_training_row

    tokenizers = {}
    for dataset, model in product(DATASETS, MODELS):
        config_path = Path("runs") / f"qwen-{method}" / dataset / method / model / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["model"] not in tokenizers:
            tokenizers[config["model"]] = AutoTokenizer.from_pretrained(
                config["model"], trust_remote_code=True, local_files_only=True)
        tokenizer = tokenizers[config["model"]]
        data_path = Path(config["data"]).relative_to(Path.cwd())
        data = read_jsonl(data_path)
        require(config["method"] == method and len(data) == config["dataset_rows"], config_path,
                "training method or dataset count mismatch")
        register(sources, config_path, "training_token_audit_config")
        register(sources, data_path, "training_token_audit_data", len(data))
        token_scopes = ("chosen", "rejected") if method == "dpo" else ("rollout_budget",)
        lengths = defaultdict(list)
        for row in data:
            _, prefix, suffixes = encode_training_row(row, tokenizer, config)
            response_lengths = [len(suffix) for suffix in suffixes] or [config["max_new_tokens"]]
            lengths["prompt"].append(len(prefix))
            for name, suffix in zip(token_scopes, response_lengths, strict=True):
                lengths[name].append(suffix)
                lengths[f"prompt_plus_{name}"].append(len(prefix) + suffix)
        for scope, values in lengths.items():
            yield dict(dataset=DATASETS[dataset], model=f"Qwen3.5-{model.upper()}", token_scope=scope,
                       n=len(values), min=min(values), p95=int(np.quantile(values, .95, method="inverted_cdf")),
                       max=max(values), max_seq_length=config["max_seq_length"], source_path=str(data_path),
                       config_source=str(config_path))


def collect_method(method, allow_partial):
    summary = Path(f"qwen35_{method}_experiment_summary")
    tables = defaultdict(list)
    sources = {}
    missing = []
    for dataset in DATASETS:
        probe_path, prior_path = inputs(dataset)
        questions, priors = read_jsonl(probe_path), read_jsonl(prior_path)
        validate_disjoint({"probe": questions, "train": priors})
        register(sources, probe_path, "locked_probe_split", len(questions))
        register(sources, prior_path, "prior_label_source", len(priors))
        for model, milestone in product(MODELS, MILESTONES):
            context = dict(dataset=DATASETS[dataset], model=f"Qwen3.5-{model.upper()}",
                           milestone=milestone, split="probe")
            checkpoint, folder, rollout_path, origin = paths(method, dataset, model, milestone)
            if not (folder / "probe.pkl").is_file():
                require(origin == "backfill", folder, "missing a shared or recovered probe")
                missing.append({**context, "status": "pending", "source_path": str(folder)})
                continue
            collect_probe(context, tables, sources, checkpoint, folder, rollout_path, origin, questions, priors)
    require(allow_partial or not missing, summary, f"{len(missing)} runs are incomplete")
    for name, rows in tables.items():
        path = summary / ("details/probe_questions.csv.gz" if name == "probe_questions" else f"tables/{name}.csv")
        write_csv(path, rows)
    behavior = list(behavior_rows(method, sources))
    write_csv(summary / "tables/behavior_status.csv", behavior)
    lengths = list(training_length_rows(method, sources))
    write_csv(summary / "tables/training_token_preflight.csv", lengths)
    write_csv(summary / "tables/probe_sources.csv", sorted(sources.values(), key=lambda row: row["path"]))
    table_rows = {f"{name}.csv": len(rows) for name, rows in tables.items() if name != "probe_questions"}
    table_rows.update({"behavior_status.csv": len(behavior), "probe_sources.csv": len(sources),
                       "training_token_preflight.csv": len(lengths)})
    if method == "grpo":
        table_rows["sft_dpo_grpo_probe_comparison.csv"] = len(DATASETS) * len(MODELS) * len(MILESTONES)
    metadata_path = summary / "details/source_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["table_rows"].update(table_rows)
    metadata["detail_rows"]["probe_questions.csv.gz"] = len(tables["probe_questions"])
    metadata["probe_backfill"] = {
        "expected_runs": len(DATASETS) * len(MODELS) * len(MILESTONES),
        "verified_runs_by_source": dict(Counter(row["generation_source"] for row in tables["probe_fits"])),
        "pending_runs": missing,
        "probe_sources_csv": "tables/probe_sources.csv",
        "generation": {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED,
                       "backfill_backend": "transformers_batched_greedy",
                       "post_training_probe_eci_ccr_measured": False},
    }
    temporary = metadata_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)
    print(f"{method.upper()}: verified {len(tables['probe_fits'])}/16, pending {len(missing)}")
    return tables["probe_fits"]


def group_key(row):
    return row["dataset"], row["model"], int(row["milestone"])


def compare(dpo, grpo):
    sft_summary = Path("qwen35_sft_experiment_summary")
    sft_probes = {group_key(row): row for row in read_csv(sft_summary / "tables/probe_fits.csv")}
    sft_rollouts = {group_key(row): row for row in read_csv(sft_summary / "tables/rollout_metrics.csv")
                    if row["split"] == "probe"}
    probe_fields = ("fit_n", "layer_1_based", "layer_validation_correct_n", "layer_validation_n",
                    "layer_validation_accuracy")
    indexed = {"sft": {key: {**sft_rollouts[key], **row} for key, row in sft_probes.items()},
               "dpo": {group_key(row): row for row in dpo}, "grpo": {group_key(row): row for row in grpo}}
    rows = []
    for key in sft_probes:
        dataset, model, milestone = key
        comparison = dict(dataset=dataset, model=model, milestone=milestone)
        for method, stages in indexed.items():
            stage = stages.get(key, {})
            comparison[f"{method}_status"] = "complete" if stage else "pending"
            for field in ("accuracy", "macro_f1", "correct_n", *probe_fields):
                comparison[f"{method}_{field}"] = stage.get(field)
            if stage and milestone == 0:
                require(all(isclose(float(stage[field]), float(indexed["sft"][key][field]))
                            for field in ("accuracy", "macro_f1", "correct_n", *probe_fields)),
                        key, f"{method}: shared reference differs from SFT")
        rows.append(comparison)
    write_csv(Path("qwen35_grpo_experiment_summary/tables/sft_dpo_grpo_probe_comparison.csv"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true", help="Export verified runs and mark pending comparisons")
    args = parser.parse_args()
    compare(*(collect_method(method, args.allow_partial) for method in METHODS))


if __name__ == "__main__":
    main()
