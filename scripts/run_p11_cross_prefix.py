"""Score frozen legal reasoning prefixes without generation or training."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
from time import perf_counter

from scripts.section3_offline_data import ARCHIVE, ROOT, jsonl, original_rollout, required

OUTPUT = ROOT / "runs/research-p1/p11_cross_prefix"
TASKS = tuple((d, s) for d in ("slja", "lexeval") for s in ("4b", "9b"))
METHODS = ("base", "sft", "grpo")
REGIMES = ("full", "first64", "answer_anchor")
HASH_SEED = "20261215"
PROTOCOL_VERSION = 1
IDENTITY = ("question_id", "case_id", "text", "labels", "answer", "task", "task_type")
LIMITS = {"max_probability_error": .012, "max_kl_error": .10, "ccr_mean_error": .012}


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def sample_ids(ids, n):
    return sorted(set(ids), key=lambda q: (digest([HASH_SEED, q]), q))[:n]


def source_paths(dataset, size, archive):
    paths = {}
    for method in METHODS:
        key = dataset, size, method, 0 if method == "base" else 100
        archived = original_rollout(archive, key)
        paths[method] = archived if archived.is_file() else original_rollout(ROOT, key)
    return paths


def checkpoint_paths(row, model_root=None, checkpoint_root=None):
    model = Path(row["model"])
    if model_root is not None:
        model = model_root / model.name
    adapter = row["checkpoint_adapter"]
    if adapter is None:
        return str(model), None
    archived = Path(adapter)
    if checkpoint_root is None and archived.is_dir():
        return str(model), str(archived)
    runs = [i for i, part in enumerate(archived.parts) if part == "runs"]
    required(bool(runs), f"Archive has no runs-relative adapter path: {archived}")
    adapter = (checkpoint_root or ROOT).joinpath(*archived.parts[runs[-1]:])
    return str(model), str(adapter)


def task_rows(paths, n):
    indexes = {}
    for method, path in paths.items():
        rows = list(jsonl(path))
        indexes[method] = {r["question_id"]: r for r in rows}
        required(len(rows) == len(indexes[method]) == 800, f"{path}: expected 800 unique questions")
    ids = sample_ids(indexes["base"], n)
    for method in METHODS:
        required(indexes[method].keys() == indexes["base"].keys(), f"{paths[method]}: different question universe")
        for q in ids:
            row = indexes[method][q]
            base = indexes["base"][q]
            required(all(row[k] == base[k] for k in IDENTITY), f"{method}/{q}: question or candidates differ")
            required(row["split"] == "test" and row["rollout_seed"] == 42 and row["sample"] == 0
                     and row["scoring_anchor"] == "[最终结论]" and row["measure_points"] == 11
                     and row["CCR_temperature"] == 1.5 and not row["length_norm"]
                     and row["candidate_protocol"] == "fixed-verbalizer-v2" and row["ccr_protocol"] == "CCR-replay",
                     f"{method}/{q}: unexpected historical protocol")
    return ids, indexes


def leakage_flags(text, labels, gold, generated_label):
    """Flag explicit answer declarations and mentions. Never edit the source."""
    # Remove report-slot headers before looking for explicit answer declarations.
    cues = r"(?:正确答案(?:为|是|选)?|最终答案(?:为|是|选)?|答案(?:为|是|选|[:：])|最终(?:应)?选(?:择)?|因此(?:应)?选(?:择)?|故(?:应)?选(?:择)?|(?:本题|故|因此)(?:应当|应)?(?:选择|选))"
    def form(label):
        escaped = re.escape(label)
        return rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])" if label.isascii() else escaped
    explicit = set()
    mentioned = set()
    for label in labels:
        pattern = form(label)
        if re.search(pattern, text, re.I):
            mentioned.add(label)
        if re.search(cues + r"\s*[:：]?\s*(?:选项\s*)?[\[（(“\"‘]*\s*" + pattern, text, re.I):
            explicit.add(label)
        if re.search(r"(?m)^\s*" + pattern + r"\s*$", text, re.I):
            explicit.add(label)
    return dict(answer_cue_labels=sorted(explicit), mentioned_labels=sorted(mentioned),
                explicit_answer_cue=bool(explicit), explicit_gold_cue=gold in explicit,
                explicit_strict_label_cue=generated_label in explicit)


def extract_prefix(tok, row):
    from legal_rl.common import final_parts, structured_slots
    from legal_rl.process_metrics import reasoning_offsets

    ids = row["generated_token_ids"]
    completion = row["completion"]
    result = dict(available=False, reason=None, ids=[], decoded_prefix="", full_prefix_text="",
                  structure_valid=bool(row.get("structure_valid")), marker_token_crossing=False,
                  dropped_boundary_chars=0, historical_curve_available=bool(row.get("CCR_curve")),
                  historical_strict_label=row["prediction"])
    try:
        before, _, _ = final_parts(completion, allow_empty=True)
    except ValueError:
        return dict(result, reason="missing_final_marker")
    if not before.strip() or not ids:
        return dict(result, reason="empty_reasoning")
    result["full_prefix_text"] = before
    if tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != completion:
        return dict(result, reason="archived_completion_token_mismatch")
    count = row.get("reasoning_tokens", 0)
    if not count:
        count, _, _, _ = reasoning_offsets(tok, ids, completion, before)
    prefix = tok.decode(ids[:count], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if not 0 < count <= len(ids) or not prefix.strip() or not before.startswith(prefix):
        return dict(result, reason="uncertain_reasoning_boundary")
    if row.get("CCR_curve"):
        required(row["CCR_curve"][-1]["t"] == count, "Archived trajectory endpoint disagrees with prefix length")
    remainder = before[len(prefix):]
    # The archived endpoint stops at the last complete token before the conclusion marker.
    result.update(available=True, ids=ids[:count], decoded_prefix=prefix, marker_token_crossing=bool(remainder),
                  dropped_boundary_chars=len(remainder), dropped_nonspace_boundary=bool(remainder.strip()),
                  special_token_n=sum(v in tok.all_special_ids for v in ids[:count]))
    # A nonempty marked prefix may be preserved even if the source failed to generate a legal conclusion.
    try:
        structured_slots(before + "[最终结论] " + row["labels"][0])
        result["complete_slots"] = True
    except ValueError:
        result["complete_slots"] = False
    result.update(leakage_flags(prefix, row["labels"], row["answer"], row["prediction"]))
    return result


def readout_metrics(curve, labels, gold):
    from legal_rl.process_metrics import integrate
    g = labels.index(gold)
    for node in curve:
        node["delta_gold"] = math.log(max(node["p_full"][g], 1e-12)) - math.log(max(node["p_blocked"][g], 1e-12))
    start, end = (curve[i]["p_full"] for i in (0, -1))
    si, ei = start.index(max(start)), end.index(max(end))
    length = curve[-1]["t"]
    auc = integrate(curve)
    return dict(curve=curve, reasoning_tokens=length, ccr_auc=auc, ccr_mean=auc/length,
                endpoint_kl=curve[-1]["d"], delta_gold_mean=integrate(curve, "delta_gold")/length,
                delta_gold_end=curve[-1]["delta_gold"], p_start=start, p_end=end,
                start_label=labels[si], end_label=labels[ei], start_correct=si == g, end_correct=ei == g,
                anchored_top1_same=si == ei, anchored_end_in_start_top_set=start[ei] == max(start),
                start_tied=start.count(max(start)) > 1, end_tied=end.count(max(end)) > 1,
                gold_full_clipped_n=sum(n["p_full"][g] < 1e-12 for n in curve),
                gold_blocked_clipped_n=sum(n["p_blocked"][g] < 1e-12 for n in curve))


def diagonal_check(new, old, limits=LIMITS):
    if not old:
        return dict(status="historical_curve_missing")
    if [n["t"] for n in new["curve"]] != [n["t"] for n in old]:
        return dict(status="offset_mismatch")
    error = dict(max_probability_error=max(
        abs(x-y) for a,b in zip(new["curve"],old) for k in ("p_full","p_blocked") for x,y in zip(a[k],b[k])),
        max_kl_error=max(abs(a["d"]-b["d"]) for a,b in zip(new["curve"],old)),
        ccr_mean_error=abs(new["ccr_mean"]-old[-1]["t"]**-1 *
                           sum((b["t"]-a["t"])*(a["d"]+b["d"])/2 for a,b in zip(old,old[1:]))))
    mismatch = any(max(range(len(old[i]["p_full"])), key=old[i]["p_full"].__getitem__) !=
                   max(range(len(new["curve"][i]["p_full"])), key=new["curve"][i]["p_full"].__getitem__)
                   for i in (0,-1))
    return dict(error, status="within_tolerance" if all(error[k]<=v for k,v in limits.items()) else "out_of_tolerance",
                endpoint_label_mismatch=bool(mismatch))


def score_key(prompt_ids, prefix, t, anchor, blocked):
    # In the blocked arm the literal source tokens are replaced by the
    # replay adapter, so equal offsets can share a score across sources.
    context = (*prompt_ids, *((0,)*t if blocked else prefix[:t]), *anchor)
    block = (len(prompt_ids),len(prompt_ids)+t,"replay") if blocked else None
    return context,block


def score_once(adapter, cache, key, candidates):
    if key not in cache:
        context, block = key
        cache[key] = adapter._candidate_scores(context,candidates,length_norm=False,block=block)
    return cache[key]


def model_signature(path):
    files = sorted(p for p in Path(path).iterdir()
                   if p.is_file() and (p.suffix==".safetensors" or p.name in
                                      ("config.json","adapter_config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja")))
    required(bool(files), f"No checkpoint files at {path}")
    # Large model shards are versioned by path, size, and nanosecond modification time.
    return [[p.name,p.stat().st_size,p.stat().st_mtime_ns] for p in files]


def checked_gpu(device):
    if device == "cpu":
        return
    import os
    selected = os.environ.get("CUDA_VISIBLE_DEVICES","")
    required(selected.startswith("GPU-") and "," not in selected and device == "cuda",
             "Pin --device cuda with a single GPU UUID in CUDA_VISIBLE_DEVICES")
    query = subprocess.check_output(
        ["nvidia-smi","-i",selected,"--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],
        text=True)
    memory,util = (int(x.strip()) for x in query.split(","))
    required(memory <= 100 and util == 0, f"{selected} currently in use: {query.strip()}")


def locked_output(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.with_suffix(".lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Another scorer owns {path}") from None
    return handle


def write_cache(path, payload):
    import os
    temporary = path.with_suffix(".tmp")
    with temporary.open("w",encoding="utf-8") as f:
        json.dump(payload,f,ensure_ascii=False,separators=(",",":"))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def score_question(adapter, rows, q, receiver, regimes):
    from legal_rl.common import prompt
    from legal_rl.process_metrics import ANCHOR, CCR_TEMPERATURE, log_distribution, positions_for

    base = rows["base"][q]
    tok = adapter.tokenizer
    prompts = {method: tuple(tok.encode(prompt(rows[method][q],tok),add_special_tokens=False)) for method in METHODS}
    required(len(set(prompts.values()))==1, f"{q}: prompt tokens are not identical")
    prompt_ids = prompts["base"]
    prefixes = {m:extract_prefix(tok,rows[m][q]) for m in METHODS}
    first64 = all(p["available"] and len(p["ids"])>=64 for p in prefixes.values())
    labels, gold = base["labels"], base["answer"]
    verbalizers = adapter.encode_candidates(labels)
    for method in METHODS:
        ref = rows[method][q]
        required(len(prompt_ids)==ref["prompt_token_count"] and adapter.anchor_ids==ref["scoring_anchor_ids"]
                 and verbalizers.token_ids==ref["candidate_token_ids"],
                 f"{method}/{q}: historical prompt length, anchor or verbalizer mismatch")
    anchors = {r:tuple(tok.encode("[答案]" if r=="answer_anchor" else ANCHOR,add_special_tokens=False)) for r in regimes}
    definitions, output, score_cache = {},[],{}
    for regime in regimes:
        for method,p in prefixes.items():
            output_row = dict(question_id=q,case_id=base["case_id"],labels=labels,gold=gold,regime=regime,
                              source=method,receiver=receiver,historical_strict_label=p["historical_strict_label"],
                              source_prefix_tokens=len(p["ids"]), first64_common=first64,
                              prompt_tokens=len(prompt_ids),status="ok")
            output.append(output_row)
            if not p["available"] or (regime=="first64" and not first64):
                output_row["status"] = p["reason"] if not p["available"] else "first64_common_ineligible"
                continue
            length = 64 if regime=="first64" else len(p["ids"])
            output_row.update(anchor_tokens=list(anchors[regime]),
                              input_prefix_digest=digest(p["ids"][:length]))
            nodes = []
            definitions[regime,method] = nodes
            for t in positions_for(length,{},11):
                full = score_key(prompt_ids,p["ids"],t,anchors[regime],False)
                blocked = score_key(prompt_ids,p["ids"],t,anchors[regime],True) if t else full
                nodes.append((t,full,blocked))
    def logs(key):
        scores = score_once(adapter,score_cache,key,verbalizers.token_ids)
        return log_distribution(scores,CCR_TEMPERATURE)
    for row in output:
        if row["status"]!="ok":
            continue
        curve = []
        for t,full,blocked in definitions[row["regime"],row["source"]]:
            lp,lq = logs(full),logs(blocked)
            p = lp.exp()
            curve.append(dict(t=t,p_full=p.tolist(),p_blocked=lq.exp().tolist(),
                              d=max(0.,float((p*(lp-lq)).sum()))))
        row.update(readout_metrics(curve,labels,gold))
        if row["source"]==receiver and row["regime"]=="full":
            old = rows[receiver][q].get("CCR_curve")
            check = diagonal_check(row,old)
            if check["status"] not in ("within_tolerance","historical_curve_missing"):
                prepared = dict(prompt_ids=list(prompt_ids),generated_ids=prefixes[receiver]["ids"],
                                trajectory_len=row["reasoning_tokens"],slot_offsets={},slot_count=0)
                native = adapter.compute_ccr_curve(base,prepared,11,"replay",CCR_TEMPERATURE)
                check["native_recheck"] = diagonal_check(native,old)
                raise ValueError(f"{q}/{receiver}: diagonal protocol mismatch {check}")
            row["diagonal"] = check
    audits = {}
    for m,p in prefixes.items():
        audits[m] = {k:v for k,v in p.items() if k not in ("ids","decoded_prefix","full_prefix_text")}
        audits[m].update(prefix_digest=digest(p["ids"]),source_prefix_tokens=len(p["ids"]),
                         prefix_text=p["decoded_prefix"], complete_reasoning_chars=len(p["full_prefix_text"]),
                         first64_common=first64,case_id=base["case_id"],question_id=q,source=m)
    return dict(cells=output,audits=audits)


def prepare(args):
    from transformers import AutoTokenizer
    from legal_rl.common import prompt
    from scripts.section3_offline_data import write_csv

    records, entries = [], []
    for dataset,size in TASKS:
        if (args.dataset and dataset!=args.dataset) or (args.size and size!=args.size):
            continue
        paths = source_paths(dataset,size,args.archive)
        ids, rows = task_rows(paths,args.questions)
        checkpoint, _ = checkpoint_paths(rows["base"][ids[0]], args.model_root, args.checkpoint_root)
        tok = AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        for rank,q in enumerate(ids,1):
            tag = dict(dataset=dataset,model_size=size,question_id=q,case_id=rows["base"][q]["case_id"])
            encoded = {m:tok.encode(prompt(rows[m][q],tok),add_special_tokens=False) for m in METHODS}
            required(all(encoded[m]==encoded["base"] and len(encoded[m])==rows[m][q]["prompt_token_count"]
                         for m in METHODS), f"{q}: historical prompt length/token identity")
            prefixes = {m:extract_prefix(tok,rows[m][q]) for m in METHODS}
            complete = all(x["available"] for x in prefixes.values())
            first64 = all(len(x["ids"])>=64 for x in prefixes.values())
            entries.append(dict(**tag,sample_rank=rank,sample_hash=digest([HASH_SEED,q]),
                                prompt_digest=digest(encoded["base"]),prompt_tokens=len(encoded["base"]),
                                sources_complete=complete,first64_common=first64))
            for m,p in prefixes.items():
                records.append(dict(**tag,source=m,source_path=str(paths[m]),source_prefix_tokens=len(p["ids"]),
                                    prefix_digest=digest(p["ids"]),first64_common=first64,
                                    **{k:v for k,v in p.items() if k not in ("ids","full_prefix_text","decoded_prefix")}))
    output = args.output/f"preflight_n{args.questions}"
    output.mkdir(parents=True,exist_ok=False)
    write_csv(output/"sample_manifest.csv",entries)
    write_csv(output/"source_audit.csv",records)


def run(args):
    import os
    import torch
    import transformers
    from legal_rl.common import load_model
    from legal_rl.models.architectures import adapter_for

    if args.device=="cuda":
        # Hold the lock for the device, across models and cache shards.
        chosen = os.environ.get("CUDA_VISIBLE_DEVICES","")
        required(re.fullmatch(r"GPU-[0-9a-f-]+",chosen) is not None,"Use a single GPU UUID")
        gpu_lock = locked_output(Path("/tmp") / f"legal-rl-p11-{chosen}.json")
        checked_gpu(args.device)
    else:
        gpu_lock = None
    scope = "smoke_native" if args.smoke else "formal"
    try:
        for dataset,size in TASKS:
            if args.dataset and dataset!=args.dataset or args.size and size!=args.size:
                continue
            paths = source_paths(dataset,size,args.archive)
            ids, rows = task_rows(paths,args.questions)
            tag = f"{dataset}-{size}"
            for receiver in METHODS:
                if args.receiver and receiver!=args.receiver:
                    continue
                subset = [q for i,q in enumerate(ids) if i%args.shards==args.shard]
                if args.smoke:
                    subset = subset[:args.smoke]
                if not subset:
                    continue
                first = rows[receiver][subset[0]]
                model_path, adaptation = checkpoint_paths(first,args.model_root,args.checkpoint_root)
                parent = args.output / scope / f"n{args.questions}" / tag / receiver
                manifest = dict(version=PROTOCOL_VERSION,task=tag,receiver=receiver,question_ids=ids,
                                sample_hash_seed=HASH_SEED,device=args.device,
                                torch_version=str(torch.__version__),transformers_version=transformers.__version__,
                                model_path=model_path,model_files=model_signature(model_path),adapter=adaptation,
                                adapter_files=model_signature(adaptation) if adaptation else None,
                                source_paths={m:str(p) for m,p in paths.items()},
                                source_signatures={m:[p.stat().st_size,p.stat().st_mtime_ns] for m,p in paths.items()},
                                engine="native_candidate_batches",regimes=list(REGIMES),
                                tolerances=LIMITS)
                for q in subset:
                    meta = rows[receiver][q]
                    required((meta["model"],meta["checkpoint_adapter"]) == (first["model"],first["checkpoint_adapter"]),
                             f"{q}: inconsistent checkpoint metadata")
                mpath = parent/"manifest.json"
                with locked_output(mpath) as manifest_lock:
                    if mpath.exists():
                        required(json.loads(mpath.read_text())==manifest,f"{mpath}: incompatible cache manifest")
                    else:
                        write_cache(mpath,manifest)
                pending = [(q,parent/f"{digest(q)}.json") for q in subset if not (parent/f"{digest(q)}.json").is_file()]
                if not pending:
                    continue
                model,tok=load_model(model_path,adaptation,device=args.device)
                scorer=adapter_for(model,tok)
                if args.device=="cuda":
                    torch.cuda.reset_peak_memory_stats()
                print(f"{scope} {tag} {receiver}: {len(pending)}/{len(subset)} pending",flush=True)
                for i,(q,path) in enumerate(pending,1):
                    with locked_output(path) as question_lock:
                        if path.is_file():
                            continue
                        start=perf_counter()
                        result=score_question(scorer,rows,q,receiver,REGIMES)
                        result.update(question_id=q,classifier_manifest=digest(manifest),elapsed_seconds=perf_counter()-start)
                        if args.device=="cuda":
                            result.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                        write_cache(path,result)
                    print(f"{scope} {tag} {receiver} {i}/{len(pending)} {q}: "
                          f"{result['elapsed_seconds']:.1f}s peak {result.get('peak_reserved_mib','CPU')} MiB",flush=True)
                del scorer,model,tok
                if args.device=="cuda":
                    torch.cuda.empty_cache()
    finally:
        if gpu_lock is not None:
            gpu_lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    parser.add_argument("--model-root",type=Path,help="Directory containing the archived base model directory names")
    parser.add_argument("--checkpoint-root",type=Path,help="Directory containing the archived adapter runs/ tree")
    parser.add_argument("--questions",type=int,default=128)
    parser.add_argument("--prepare",action="store_true",help="Audit hash sampling, prompts and prefixes without model weights")
    parser.add_argument("--smoke",type=int,default=0,help="Score this many questions per shard in a distinct smoke cache")
    parser.add_argument("--dataset",choices=("slja","lexeval"))
    parser.add_argument("--size",choices=("4b","9b"))
    parser.add_argument("--receiver",choices=METHODS)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    if not 1<=args.questions<=800 or args.smoke<0 or not 0<=args.shard<args.shards:
        parser.error("Invalid sample, shard, or batch settings")
    prepare(args) if args.prepare else run(args)


if __name__=="__main__":
    main()
