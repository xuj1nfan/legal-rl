"""Canonical slot names and parsing patterns for recorded trajectories."""
import re

SLOTS = ('facts', 'rule', 'exception')
STATES = ('yes', 'no', 'unknown')
MARKERS = dict(zip((*SLOTS, 'final'), ('事实要素', '规范匹配', '例外/抗辩审查', '最终结论')))
ALIASES = {name: key for key, value in MARKERS.items() for name in (key, value)}


def slot_pattern(slot):
    return rf'\[(?:{re.escape(MARKERS[slot])}|{slot})\]'


ANY_SLOT = re.compile(r'\[(' + '|'.join(map(re.escape, ALIASES)) + r')\]', re.I)
STATE = r'(yes|no|unknown)\s*[:：]'
