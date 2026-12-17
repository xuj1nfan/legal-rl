import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from .structure import ALIASES, ANY_SLOT, SLOTS, STATE, STATES, slot_pattern


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows, *, append=False, line_buffered=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8",
              buffering=1 if line_buffered else -1) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def saved_jsonl_prefix(path, inputs, fields, settings):
    path = Path(path)
    if not path.is_file():
        return []
    # A killed writer can leave a partial final line. Validate the completed
    # prefix and discard only an unterminated record before appending.
    with path.open('rb') as handle:
        data = handle.read()
    complete_end = data.rfind(b'\n') + 1
    saved = [json.loads(line) for line in data[:complete_end].split(b'\n') if line.strip()]
    tail = data[complete_end:]
    tail_complete = False
    if tail.strip():
        try:
            saved.append(json.loads(tail))
            tail_complete = True
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    if len(saved) > len(inputs) or any(
        any(row.get(key) != source.get(key) for key in fields)
        or any(row.get(key) != value for key, value in settings.items())
        for row, source in zip(saved, inputs)
    ):
        raise ValueError(f"{path}: saved rows do not match the input prefix and run settings")
    if tail:
        with path.open('r+b') as handle:
            if tail_complete:
                handle.seek(0, 2)
                handle.write(b'\n')
            else:
                handle.truncate(complete_end)
    return saved


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_text_model(model_path, dtype, attn_implementation):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    options = dict(dtype=dtype, attn_implementation=attn_implementation, trust_remote_code=True)
    if config.model_type not in ('gemma4', 'gemma4_unified'):
        return AutoModelForCausalLM.from_pretrained(model_path, config=config, **options)

    # Both multimodal checkpoints store the text decoder under language_model.
    # Instantiate only the native text class so unused modality towers do not
    # consume VRAM or introduce unused trainable DDP parameters.
    text = config.get_text_config()
    if config.eos_token_id is not None:
        text.eos_token_id = config.eos_token_id
    model, loading = AutoModelForCausalLM.from_pretrained(
        model_path, config=text, key_mapping={r'^model\.language_model\.': 'model.'},
        output_loading_info=True, **options)
    if loading['missing_keys'] or loading['mismatched_keys']:
        raise ValueError(f'Incomplete Gemma 4 text weights: {loading}')
    return model


def load_model(model_path, adapter=None, train=False, device="cpu", attn_implementation="eager", dtype=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    resolved_dtype = dtype or (torch.float32 if torch.device(device).type == "cpu" else torch.bfloat16)
    model = load_text_model(model_path, resolved_dtype, attn_implementation)
    model.to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    model.train(train)
    return model, tokenizer


TASK_SEMANTICS = {
    "judgment": "本题为单被告罪名判断：核验犯罪事实、规范要件及可能的抗辩。",
    "rule_yn": "本题为封闭前提规则适用或蕴含判断：核验事实与规则或命题及其限定，审查反例。",
    "case_choice": "本题为案例选择：比较选项与案情、规则及例外。",
    "similar_case": "本题为相似案例匹配：比较案例的关键事实、法律问题及区别。",
    "legal_interp": "本题为法律解释：结合文本审查条款含义及限定条件。",
    "legal_qa": "本题为法律问答：审查问题、相关法律规则和例外。",
    "general": "本题为法律推理：核验事实、适用规则及可能的例外。",
}


def prompt_text(row):
    labels = ", ".join(row["labels"])
    task = row.get("task", "").lower()
    if task.startswith("judgment") or task in ("charge", "charge_prediction"):
        key = "judgment"
    elif task.startswith("rule_") or "nli" in task:
        key = "rule_yn"
    elif task.startswith("case_") or task == "legal_mcqa":
        key = "case_choice"
    elif task.startswith("similar_"):
        key = "similar_case"
    elif task.startswith("legal_interp"):
        key = "legal_interp"
    elif task.startswith("qa_") or task.startswith("legal_qa"):
        key = "legal_qa"
    else:
        key = "general"
    semantics = TASK_SEMANTICS[key] + "\n"
    if task == 'charge_prediction':
        semantics += ("只依据所载案情。前两槽的 yes 表示事实要素成立、规范要件满足，no 表示相反。"
                      "例外槽的 yes 表示有需要保留的例外、抗辩或可能影响定性的情形，"
                      "no 表示排除；材料不足以判断时用 unknown。每槽用一两句说明。\n")
    text = (semantics + "忽略题干中残留的旧简短输出要求；理由可用中文或与题干一致的语言。[最终结论] 必须原样输出给定选项之一，不得翻译或加标点。请根据案情或前提判断，按固定格式逐行输出。状态只能是 yes、no 或 unknown，"
            "每行冒号后简要说明。最终标签必须从给定选项中原样选择。\n"
            f"选项：{labels}\n问题：{row['text']}\n"
            "严格采用下面的四行格式，示例状态应按实际判断替换：\n"
            "[事实要素] yes: 简短理由\n[规范匹配] yes: 简短理由\n"
            "[例外/抗辩审查] no: 简短理由\n[最终结论] <选项原文>\n"
            "每个槽位标记后直接输出 yes、no 或 unknown，再接冒号和理由。"
            "[最终结论] 与选项原文之间必须恰好一个空格，且在同一行输出。不要输出‘状态’、‘标签’等字段名，"
            "不要输出尖括号、代码围栏或四行以外的内容。")
    return text


def render_prompt(text, tokenizer):
    if getattr(tokenizer, 'chat_template', None):
        # Both model families consume this template variable. Keep the
        # tokenizer-rendered empty control channel when the template emits one.
        return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    return text + "\n"


def prompt(row, tokenizer):
    return render_prompt(prompt_text(row), tokenizer)


def final_parts(completion, *, allow_empty=False):
    """Return reasoning, literal final marker/separator and first nonempty answer line."""
    match = re.search(slot_pattern("final"), completion, re.I)
    if match is None:
        raise ValueError('Missing final marker')
    tail = completion[match.end():]
    stripped = tail.lstrip()
    if not stripped:
        if allow_empty:
            return completion[:match.start()], match.group() + tail, ''
        raise ValueError('Empty conclusion')
    separator = tail[:len(tail)-len(stripped)]
    return completion[:match.start()], match.group() + separator, stripped.splitlines()[0].strip()


def structured_slots(completion):
    """Validate exactly one ordered occurrence of every reasoning slot before final."""
    markers = list(ANY_SLOT.finditer(completion))
    if [ALIASES[m.group(1).lower()] for m in markers] != list(SLOTS) + ['final']:
        raise ValueError('Missing, repeated or unordered structured slot')
    spans = {}
    for index, slot in enumerate(SLOTS):
        begin, end = markers[index].end(), markers[index+1].start()
        if not re.match(r"\s*(yes|no|unknown)\s*[:：]", completion[begin:end], re.I):
            raise ValueError(f'Invalid state in slot {slot}')
        spans[slot] = end
    final_parts(completion)
    return spans


def validate_structure(completion):
    try:
        structured_slots(completion)
        return True
    except ValueError:
        return False


def parse(text, labels):
    slots = {}
    for slot in SLOTS:
        match = re.search(rf"{slot_pattern(slot)}\s*{STATE}", text, re.I)
        slots[slot] = match.group(1).lower() if match else None
    try:
        answer = final_parts(text)[2]
    except ValueError:
        answer = None
    return slots, answer if answer in labels else None


def tokenized_boundaries(tokenizer, text, boundaries):
    """Encode ONCE; map character boundaries to (floor, ceil) token boundaries.

    A crossing BPE token belongs to both character regions. Callers conservatively
    mask it with reasoning (ceil) and include it in answer likelihood (floor).
    Slow fallback locates the longest common prefix against full-sequence IDs;
    it never concatenates independently encoded fragments.
    """
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(encoded['input_ids'])
        offsets = encoded['offset_mapping']
        if len(offsets) != len(ids) or any(e <= b for b, e in offsets):
            raise ValueError('Unusable offset mapping')
    except (NotImplementedError, TypeError, AttributeError, KeyError, ValueError):
        ids = tokenizer.encode(text, add_special_tokens=False)
        offsets = None
    positions = {}
    for name, char in boundaries.items():
        if not 0 <= char <= len(text):
            raise ValueError(f'Character boundary {name} outside text')
        if offsets is not None:
            floor = next((i for i, (_, end) in enumerate(offsets) if end > char), len(ids))
            ceil = floor + int(floor < len(ids) and offsets[floor][0] < char)
        else:
            prefix = tokenizer.encode(text[:char], add_special_tokens=False)
            floor = 0
            while floor < min(len(prefix), len(ids)) and prefix[floor] == ids[floor]:
                floor += 1
            ceil = min(len(ids), floor + int(floor < len(prefix)))
        positions[name] = (floor, ceil)
    return ids, positions


@torch.no_grad()
def generate(model, tokenizer, prefix, n=1, max_new_tokens=256, temperature=0.8, *, return_tokens=False):
    inputs = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(model.device)
    result = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                            temperature=temperature if temperature > 0 else None,
                            num_return_sequences=n, pad_token_id=tokenizer.pad_token_id)
    if not return_tokens:
        return [tokenizer.decode(ids[inputs.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False) for ids in result]
    prompt_ids = inputs.input_ids[0].tolist()
    generated = result[:, len(prompt_ids):].tolist()
    completions = tokenizer.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return completions, prompt_ids, generated


def target_logprobs(logits, targets):
    return logits.float().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)


@torch.no_grad()
def label_logprobs(model, tokenizer, prefix, labels, normalize=True):
    """Label sequence scores after the literal prefix, including its separator.

    Use final_prefix() to preserve the generated space/newline separator. No
    whitespace is implicitly inserted, and the entire candidate is tokenized once.
    """
    scores = []
    for label in labels:
        ids, boundaries = tokenized_boundaries(tokenizer, prefix + label, {'answer': len(prefix)})
        start = boundaries['answer'][0]
        if not 0 < start < len(ids):
            raise ValueError('Cannot isolate nonempty label after prefix')
        inputs = torch.tensor([ids], device=model.device)
        logits = model(inputs).logits[0, start-1:-1].float()
        target = inputs[0, start:]
        scores.append(target_logprobs(logits, target).sum())
    scores = torch.stack(scores)
    return scores.log_softmax(0) if normalize else scores


def final_prefix(prompt_text, completion):
    before, marker_and_sep, _ = final_parts(completion)
    return prompt_text + before + marker_and_sep


def flip_prefix(prompt_text, completion, slot, unknown_target='skip'):
    if unknown_target not in ('skip', 'yes', 'no'):
        raise ValueError('unknown_target must be skip, yes or no')
    pattern = rf"({slot_pattern(slot)}\s*)(yes|no|unknown)(\s*[:：])[^\r\n]*"
    match = re.search(pattern, completion, re.I)
    if not match:
        return None
    state = match.group(2).lower()
    if state == 'unknown':
        if unknown_target == 'skip': return None
        flipped = unknown_target
    else:
        flipped = 'no' if state == 'yes' else 'yes'
    return prompt_text + completion[:match.start()] + match.group(1) + flipped + match.group(3)
