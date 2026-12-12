"""Complete the locked Qwen3.5 probe split using saved post-training checkpoints."""
import argparse
from collections import Counter
from fcntl import LOCK_EX, flock
from pathlib import Path
import pickle
import time

import torch

from legal_rl.common import load_model, parse, prompt, read_jsonl, seed_all, write_jsonl
from legal_rl.diagnose import NODES, fit_probes, node_prefixes
from legal_rl.models.config import checkpoint_source
from legal_rl.splits import validate_disjoint


DATASETS = {"slja": "SLJA", "lexeval": "LexEval"}
MODELS = ("4b", "9b")
METHODS = ("dpo", "grpo")
MILESTONES = (0, 25, 50, 100)
RUN_ROOT = Path("runs/qwen-probe-backfill")
HISTORICAL = {
    "slja": "slja-4b-checkpoint-100-20261207T033409Z",
    "lexeval": "lexeval-4b-checkpoint-100-20261207T042756Z",
}
SEED = 42
MAX_NEW_TOKENS = 512
IDENTITY = ("question_id", "case_id", "task_type", "split", "text", "labels", "answer")


def inputs(dataset):
    data = Path("runs") / f"{dataset}-v1" / "data"
    return data / "probe.jsonl", data / "train.jsonl"


def paths(method, dataset, model, milestone):
    tag = f"checkpoint-{milestone:03d}"
    checkpoint = Path("runs") / f"qwen-{method}" / dataset / method / model / tag
    if milestone == 0:
        baseline = Path("runs") / f"{dataset}-qwen"
        return (checkpoint, baseline / "evaluation" / model / tag,
                baseline / "mechanism" / model / "probe.jsonl", "shared_base")
    if method == "dpo" and model == "4b" and milestone == 100:
        folder = Path("runs/qwen-dpo-probes/full") / HISTORICAL[dataset]
        return checkpoint, folder, folder / "probe.jsonl", "recovered_run"
    folder = RUN_ROOT / method / dataset / model / tag
    return checkpoint, folder, folder / "probe.jsonl", "backfill"


def same_question(row, source):
    return all(row[key] == source[key] for key in IDENTITY)


def atomic_rows(path, rows):
    temp = path.with_suffix(".tmp")
    write_jsonl(temp, rows)
    temp.replace(path)


@torch.no_grad()
def generate_batch(model, tokenizer, token_ids):
    tokens = tokenizer.pad({"input_ids": token_ids}, padding_side="left", padding=True,
                           return_attention_mask=True, return_tensors="pt").to(model.device)
    generated = model.generate(**tokens, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                               temperature=None, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(generated[:, tokens.input_ids.shape[1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)


@torch.no_grad()
def hidden_batch(model, tokenizer, token_ids):
    tokens = tokenizer.pad({"input_ids": token_ids}, padding_side="right", padding=True,
                           return_attention_mask=True, return_tensors="pt").to(model.device)
    result = model(**tokens, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    batch = torch.arange(len(token_ids), device=model.device)
    last = tokens.attention_mask.sum(dim=1) - 1
    return torch.stack([state[batch, last] for state in result.hidden_states[1:]], dim=1).float().cpu().numpy()


def batches(pending, encoded, batch_size, process):
    """Bucket similar lengths and retry an out-of-memory batch at half the size."""
    pending = sorted(pending, key=lambda key: len(encoded[key]))
    start = 0
    while start < len(pending):
        keys = pending[start:start + batch_size]
        try:
            results = process([encoded[key] for key in keys])
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
        else:
            start += len(keys)
            yield keys, results
            continue
        torch.cuda.empty_cache()
        print(f"Retrying at batch size {batch_size}", flush=True)


def run(method, dataset, model_size, milestone, generation_batch, feature_batch):
    checkpoint, folder, output, source = paths(method, dataset, model_size, milestone)
    if source != "backfill":
        raise ValueError(f"{method}/{dataset}/{model_size}/{milestone} already has {source} artifacts")
    folder.mkdir(parents=True, exist_ok=True)
    base, adapter, model_id, resolved_checkpoint, kind = checkpoint_source(checkpoint, None, None)
    probe_path, prior_path = inputs(dataset)
    rows = read_jsonl(probe_path)
    priors = read_jsonl(prior_path)
    validate_disjoint({"probe": rows, "train": priors})
    expected = {row["question_id"]: row for row in rows}
    if len(rows) != 400 or len(expected) != 400:
        raise ValueError(f"{probe_path}: expected 400 unique probe questions")
    for row in rows:
        row.update(id=row["question_id"], task=row["task_type"])
    metadata = dict(model=model_id, checkpoint_adapter=adapter, checkpoint=resolved_checkpoint,
                    checkpoint_kind=kind, prediction_source="first_rollout_final",
                    rollout_temperature=0.0, rollout_max_new_tokens=MAX_NEW_TOKENS,
                    rollout_seed=SEED, rollout_backend="transformers_batched_greedy")

    partial = folder / "probe-partial.jsonl"
    saved = {}
    if partial.exists():
        for row in read_jsonl(partial):
            key = row["question_id"]
            if (key in saved or key not in expected or not same_question(row, expected[key])
                    or any(row.get(field) != value for field, value in metadata.items())):
                raise ValueError(f"{partial}: mismatched or duplicate result for {key}")
            saved[key] = row

    if output.is_file() and all((folder / name).is_file() for name in ("probe.pkl", "probe-invalid.jsonl")):
        print(f"Already complete: {folder}", flush=True)
        return
    seed_all(SEED)
    model, tokenizer = load_model(base, adapter, device="cuda:0")
    started = time.monotonic()
    pending = [key for key in expected if key not in saved]
    encoded = {key: tokenizer.encode(prompt(expected[key], tokenizer), add_special_tokens=False)
               for key in pending}
    for keys, completions in batches(pending, encoded, generation_batch,
                                     lambda ids: generate_batch(model, tokenizer, ids)):
        for key, completion in zip(keys, completions, strict=True):
            row = expected[key]
            slots, answer = parse(completion, row["labels"])
            result = {**row, **metadata, "sample": 0, "completion": completion,
                      "slots": slots, "prediction": answer, "correct": answer == row["answer"]}
            saved[key] = result
        atomic_rows(partial, saved.values())
        print(f"Generated {len(saved)}/{len(rows)} ({time.monotonic() - started:.0f}s)", flush=True)
    rollouts = [saved[row["question_id"]] for row in rows]
    atomic_rows(output, rollouts)
    torch.cuda.empty_cache()

    invalid, eligible, encoded = [], [], {}
    for row in rollouts:
        try:
            prefixes = node_prefixes(prompt(row, tokenizer), row["completion"])
            if row["prediction"] not in row["labels"]:
                raise ValueError("Invalid prediction")
        except ValueError as error:
            invalid.append({**row, "diagnostic_status": str(error)})
            continue
        for node in NODES:
            encoded[len(eligible), node] = tokenizer.encode(prefixes[node], add_special_tokens=False)
        eligible.append(row)

    features = [{} for _ in eligible]
    extracted = 0
    feature_batches = batches(encoded, encoded, feature_batch, lambda ids: hidden_batch(model, tokenizer, ids))
    for batch_index, (keys, values) in enumerate(feature_batches, 1):
        for (row_index, node), value in zip(keys, values, strict=True):
            features[row_index][node] = value.copy()
        extracted += len(keys)
        if batch_index % 10 == 0 or extracted == len(encoded):
            print(f"Extracted {extracted}/{len(encoded)} node vectors ({time.monotonic() - started:.0f}s)",
                  flush=True)
    print(f"Fitting probes on {len(eligible)} trajectories", flush=True)
    bundle = fit_probes(eligible, features, seed=SEED, prior_rows=priors)
    bundle.update(model=base, adapter=adapter)
    atomic_rows(folder / "probe-invalid.jsonl", invalid)
    temporary = folder / "probe.tmp"
    with temporary.open("wb") as handle:
        pickle.dump(bundle, handle)
    temporary.replace(folder / "probe.pkl")
    print(f"Finished {folder} in {time.monotonic() - started:.0f}s. "
          f"{len(eligible)} fit rows, exclusions {dict(Counter(r['diagnostic_status'] for r in invalid))}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("milestone", type=int, nargs="+", choices=MILESTONES[1:])
    parser.add_argument("--generation-batch", type=int, default=24)
    parser.add_argument("--feature-batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.generation_batch, args.feature_batch) < 1:
        parser.error("Batch sizes must be positive")
    for milestone in args.milestone:
        _, folder, _, source = paths(args.method, args.dataset, args.model, milestone)
        if source != "backfill":
            parser.error(f"{folder} already has {source} artifacts")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "runner.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            run(args.method, args.dataset, args.model, milestone, args.generation_batch, args.feature_batch)


if __name__ == "__main__":
    main()
