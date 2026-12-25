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


# words that say what a number is about: a rewording must keep exactly these
SUBJECTS = {"function": r"functions?", "test": r"tests?", "assertion": r"assertions?", "line": r"lines?",
            "complexity": r"complexity", "documentation": r"documentation", "comment": r"comments?",
            "survive": r"surviv\w*", "imported": r"import\w*", "review": r"review\w*", "pull request": r"pull request",
            "approved": r"approv\w*", "changes requested": r"changes[ _]requested"}
# a rewording may not bring these in: judgements about a person, or a reversed or added claim
FORBIDDEN = (r"not|no|never|without|hardly|barely|only|merely|just|all|most|every|none|"
             r"excellent|great|good|impressive|significant\w*|substantial\w*|major|minor|trivial|poor\w*|bad|"
             r"lazy|best|worst|well|clean\w*|bug\w*|fix\w*|broke\w*|fail\w*|remov\w*|delet\w*|reject\w*|copied|stole")
PATHLIKE = re.compile(r"[\w/\\-]+\.(?:py|js|jsx|ts|tsx|java|md|json|txt|ya?ml)\b|#\d+|%")


def _ordered_numbers(text: str) -> list:
    words = "|".join(WORDS_FOR_NUMBERS)
    found = re.findall(rf"\b[0-9a-f]{{7,40}}\b|\d+(?:\.\d+)?|\b(?:{words})\b", text.lower())
    return [str(float(WORDS_FOR_NUMBERS[f])).rstrip("0").rstrip(".") if f in WORDS_FOR_NUMBERS else f for f in found]


def rejection_reason(candidate: str, template: str) -> str | None:
    """
    Why `candidate` may not replace the template sentence, or None if it may. Strict on purpose: a
    refused rewording only means the template is shown. It cannot catch every change of meaning, so
    people still read a sample before release.
    """
    if not candidate:
        return "empty"
    if "\n" in candidate or len(candidate) > 1.5 * len(template) + 40:
        return "too long or several lines"
    if _ordered_numbers(candidate) != _ordered_numbers(template):
        return "numbers or ids added, dropped or reordered"
    if sorted(PATHLIKE.findall(candidate)) != sorted(PATHLIKE.findall(template)):
        return "file names, # or % changed"
    low, source = candidate.lower(), template.lower()
    for name, pattern in SUBJECTS.items():
        if bool(re.search(rf"\b(?:{pattern})\b", low)) != bool(re.search(rf"\b(?:{pattern})\b", source)):
            return f"changes what is described ({name})"
    new = set(re.findall(rf"\b(?:{FORBIDDEN})\b", low)) - set(re.findall(rf"\b(?:{FORBIDDEN})\b", source))
    if new or ("n't" in low and "n't" not in source):
        return "adds a judgement or negation"
    return None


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
    if rejection_reason(candidate, template_sentence) is None:
        return {"text": candidate, "source": "reworded", "rejected": False}
    return {"text": template_sentence, "source": "template", "rejected": True}
