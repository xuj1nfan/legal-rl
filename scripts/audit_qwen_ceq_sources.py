"""Verify the known LexEval exclusions against the frozen and upstream inputs."""
import json
from hashlib import file_digest, sha256
from pathlib import Path
import re


EXCLUSIONS = Path(__file__).resolve().parents[1] / 'data' / 'ceq_lexeval_exclusions.json'
OPTION_LINE = re.compile(r'(?m)^\s*([A-D])\s*[:：]')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def audit_lexeval_exclusions(raw_directory, packaged_test, frozen_test):
    exclusions = json.loads(EXCLUSIONS.read_text(encoding='utf-8'))
    with packaged_test.open(encoding='utf-8') as handle:
        packaged = {row['question_id']: row for line in handle if (row := json.loads(line))}
    with frozen_test.open(encoding='utf-8') as handle:
        frozen = {row['question_id']: row for line in handle if (row := json.loads(line))}
    sources = {}
    findings = []
    for question_id, finding in exclusions.items():
        if question_id not in frozen:
            continue
        record, view = packaged[question_id], frozen[question_id]
        subset, number = record['meta']['source_id'].split(':')
        source_path = raw_directory / record['meta']['source_file']
        if source_path not in sources:
            with source_path.open(encoding='utf-8') as handle:
                entries = [json.loads(line) for line in handle if line.strip()]
            sources[source_path] = entries, digest(source_path)
        entries, source_hash = sources[source_path]
        upstream = entries[int(number) - 1]
        text = upstream['input']
        marks = list(OPTION_LINE.finditer(text))
        if [mark[1] for mark in marks[-4:]] != list('ABCD'):
            raise ValueError(f'{question_id}: could not locate upstream options')
        marks = marks[-4:]
        stem = text[:marks[0].start()].strip()
        options = {mark[1]: text[mark.end():end].strip()
                   for mark, end in zip(marks, [m.start() for m in marks[1:]] + [len(text)], strict=True)}
        gold = upstream['answer'].strip()
        if subset != view['meta']['subset'] or stem != record['fact'] or options != record['options']:
            raise ValueError(f'{question_id}: upstream payload differs from the export; review the preprocessing')
        expected_text = stem + '\n\n' + '\n'.join(f'{k}. {v}' for k, v in options.items())
        if view['text'] != expected_text or gold != record['answer'] or gold != view['answer']:
            raise ValueError(f'{question_id}: frozen test differs from the verified input')
        findings.append({
            'question_id': question_id, **finding, 'gold': gold,
            'upstream_file': str(source_path), 'upstream_source_id': record['meta']['source_id'],
            'upstream_file_sha256': source_hash, 'stem_chars': len(stem),
            'stem_sha256': sha256(stem.encode()).hexdigest(),
            'upstream_stem_matches_export': True, 'options_and_gold_match_frozen': True,
        })
    return findings
