"""Default verifier for legal-label outcome and four-slot format rewards."""
from dataclasses import dataclass
import re

from ..common import final_parts, parse, structured_slots
from ..structure import ANY_SLOT, MARKERS, SLOTS, STATE


def canonical_format(text):
    try:
        structured_slots(text)
        markers = list(ANY_SLOT.finditer(text))
        if (text[:markers[0].start()].strip()
                or [m.group(1) for m in markers] != list(MARKERS.values())):
            return False
        for start, end in zip(markers[:len(SLOTS)], markers[1:]):
            body = text[start.end():end.start()]
            if not re.fullmatch(rf'\s*{STATE}\s*\S.*', body, re.S):
                return False
        _, _, answer = final_parts(text)
        return text[markers[-1].end():].strip() == answer
    except ValueError:
        return False


@dataclass(frozen=True)
class Verification:
    prediction: str | None
    legal: bool
    format_reward: float
    correctness_reward: float


class LegalVerifier:
    """Call with the generated completion and the original training data row."""

    def __call__(self, completion, row):
        _, prediction = parse(completion, row['labels'])
        return Verification(prediction=prediction, legal=prediction is not None,
                            format_reward=float(prediction is not None and canonical_format(completion)),
                            correctness_reward=float(prediction is not None and prediction == row['answer']))
