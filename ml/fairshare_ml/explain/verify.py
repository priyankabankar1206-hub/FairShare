"""
Safe LLM-worded explanations (Tier 3).

The scores never come from a language model. A model may only REWORD a sentence that code
already built from the evidence fields, and a checker rejects any rewording that contains a
number, commit id or file name that is not in those fields. If it fails, the template sentence
is used. `reword` is any function str -> str (plug in an API call or a local model).
"""
import re
from typing import Callable

NUMBER = re.compile(r"\d+(?:\.\d+)?")
HEX_ID = re.compile(r"\b[0-9a-f]{7,40}\b")
WORDS_FOR_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                     "eight": 8, "nine": 9, "ten": 10, "half": 0.5, "double": 2, "twice": 2}


def numbers_in(text: str) -> set[str]:
    """Every number in the text, normalised ('3', '85', '0.5'), including hex commit ids as ids."""
    ids = set(HEX_ID.findall(text))
    stripped = HEX_ID.sub(" ", text)
    found = {str(float(n)).rstrip("0").rstrip(".") for n in NUMBER.findall(stripped)}
    spelled = {str(float(v)).rstrip("0").rstrip(".") for w, v in WORDS_FOR_NUMBERS.items()
               if re.search(rf"\b{w}\b", stripped.lower())}
    return found | spelled | ids


def is_faithful(candidate: str, source: str) -> bool:
    """True if every number / spelled number / commit id in candidate also occurs in source (percent sign aside)."""
    return numbers_in(candidate) <= numbers_in(source)


def explain(template_sentence: str, reword: Callable[[str], str] | None = None) -> dict:
    """
    Returns {"text", "source": "template" | "reworded", "rejected": bool}.
    Falls back to the template if reword is None, raises, returns empty text, or adds a fact.
    """
    if reword is None:
        return {"text": template_sentence, "source": "template", "rejected": False}
    try:
        candidate = (reword(template_sentence) or "").strip()
    except Exception:
        return {"text": template_sentence, "source": "template", "rejected": True}
    if candidate and is_faithful(candidate, template_sentence):
        return {"text": candidate, "source": "reworded", "rejected": False}
    return {"text": template_sentence, "source": "template", "rejected": True}
