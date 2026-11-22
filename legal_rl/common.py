import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

SLOTS = ("facts", "rule", "exception")
STATES = ("yes", "no", "unknown")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(model_path, adapter=None, train=False, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        attn_implementation="eager", trust_remote_code=True,
    )
    model.to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    model.train(train)
    return model, tokenizer


def prompt(row, tokenizer):
    labels = ", ".join(row["labels"])
    if 'nli' in row.get('task', '').lower():
        semantics = ("本题为封闭前提法律 NLI，只依据给定前提判断，不能补充外部事实。"
                     "[facts] 核验前提事实；[rule] 审查逻辑蕴含或规范推导；"
                     "[exception] 审查反例、限定条件或冲突前提：存在则 yes，不存在则 no，"
                     "只有信息不足以判断时才用 unknown。\n")
    else:
        semantics = ("本题为单被告罪名判断。[facts] 核验罪名事实要件；[rule] 审查规范匹配；"
                     "[exception] 审查例外或抗辩：成立则 yes，不成立则 no，信息不足则 unknown。\n")
    text = (semantics + "请根据案情或前提判断，按固定格式逐行输出。状态只能是 yes、no 或 unknown，"
            "每行冒号后简要说明。最终标签必须从给定选项中原样选择。\n"
            f"选项：{labels}\n问题：{row['text']}\n"
            "严格采用下面的四行格式，示例状态应按实际判断替换：\n"
            "[facts] yes: 简短理由\n[rule] yes: 简短理由\n"
            "[exception] no: 简短理由\n[final] <选项原文>\n"
            "每个槽位标记后直接输出 yes、no 或 unknown，再接冒号和理由。"
            "[final] 与选项原文之间必须恰好一个空格，且在同一行输出。不要输出‘状态’、‘标签’等字段名，"
            "不要输出尖括号、代码围栏或四行以外的内容。")
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return text + "\n"


def final_parts(completion):
    """Return reasoning, literal final marker/separator and first nonempty answer line."""
    match = re.search(r"\[final\]", completion, re.I)
    if match is None:
        raise ValueError('Missing final marker')
    tail = completion[match.end():]
    stripped = tail.lstrip()
    if not stripped:
        raise ValueError('Empty conclusion')
    separator = tail[:len(tail)-len(stripped)]
    return completion[:match.start()], match.group() + separator, stripped.splitlines()[0].strip()


def structured_slots(completion):
    """Validate exactly one ordered occurrence of every reasoning slot before final."""
    markers = list(re.finditer(r"\[(facts|rule|exception|final)\]", completion, re.I))
    if [m.group(1).lower() for m in markers] != list(SLOTS) + ['final']:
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
        match = re.search(rf"\[{slot}\]\s*(yes|no|unknown)\s*[:：]", text, re.I)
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
def generate(model, tokenizer, prefix, n=1, max_new_tokens=256, temperature=0.8):
    inputs = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(model.device)
    result = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                            temperature=temperature if temperature > 0 else None,
                            num_return_sequences=n, pad_token_id=tokenizer.pad_token_id)
    return [tokenizer.decode(ids[inputs.input_ids.shape[1]:], skip_special_tokens=True) for ids in result]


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
        scores.append(logits.log_softmax(-1).gather(1, target[:, None]).sum())
    scores = torch.stack(scores)
    return scores.log_softmax(0) if normalize else scores


def final_prefix(prompt_text, completion):
    before, marker_and_sep, _ = final_parts(completion)
    return prompt_text + before + marker_and_sep


def flip_prefix(prompt_text, completion, slot, unknown_target='skip'):
    if unknown_target not in ('skip', 'yes', 'no'):
        raise ValueError('unknown_target must be skip, yes or no')
    pattern = rf"(\[{slot}\]\s*)(yes|no|unknown)(\s*[:：])[^\r\n]*"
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
