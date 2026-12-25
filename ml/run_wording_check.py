"""
Test the wording guard with a real language model on evidence sentences from simulated teams.

  python run_wording_check.py --provider hf                      # small local model (downloads once)
  python run_wording_check.py --provider anthropic               # needs ANTHROPIC_API_KEY; costs money

Writes results/wording_check.csv with every template, the model's rewording, and why it was rejected.
READ the accepted rows: the guard cannot catch every change of meaning. Only simulated data is sent.
"""
import argparse
import csv
import json
import os
import tempfile
import urllib.request
from pathlib import Path

from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.explain.evidence import repository_evidence, review_sample
from fairshare_ml.explain.verify import rejection_reason

PROMPT = ("Reword this sentence in plain English. Keep every number, id and fact, in the same order. "
          "Add nothing and judge nobody. Reply with the sentence only.\n\n")


def hf_rewriter(name: str):
    from transformers import pipeline
    generate = pipeline("text-generation", model=name)

    def reword(text: str) -> str:
        chat = [{"role": "user", "content": PROMPT + text}]
        return generate(chat, max_new_tokens=120, do_sample=False)[0]["generated_text"][-1]["content"]

    return reword


def anthropic_rewriter(name: str):
    key = os.environ["ANTHROPIC_API_KEY"]

    def reword(text: str) -> str:
        body = json.dumps({"model": name, "max_tokens": 200,
                           "messages": [{"role": "user", "content": PROMPT + text}]}).encode()
        request = urllib.request.Request("https://api.anthropic.com/v1/messages", body, {
            "content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(request, timeout=60) as response:
            blocks = json.load(response)["content"]
        return "".join(b.get("text", "") for b in blocks)

    return reword


def sentences(n: int) -> list:
    with tempfile.TemporaryDirectory() as tmp:
        sim = simulate(["heavy_lifter", "steady", "tester"], 7, weeks=4)
        request = {"team_id": "w", "repo_path": str(write_repo(sim, Path(tmp) / "r")), "members": members_for(sim)}
        return review_sample(repository_evidence(request, max_items=20), n)


def check(templates: list, reword) -> list:
    rows = []
    for template in templates:
        try:
            candidate = (reword(template) or "").strip()
            reason = rejection_reason(candidate, template)
        except Exception as error:
            candidate, reason = "", f"model error: {type(error).__name__}"
        rows.append({"template": template, "rewording": candidate, "accepted": reason is None, "reason": reason or ""})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, choices=("hf", "anthropic"))
    parser.add_argument("--model", help="default: Qwen/Qwen2.5-0.5B-Instruct or claude-haiku-5-5")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--out", default="results/wording_check.csv")
    args = parser.parse_args()
    if args.provider == "hf":
        reword = hf_rewriter(args.model or "Qwen/Qwen2.5-0.5B-Instruct")
    else:
        reword = anthropic_rewriter(args.model or "claude-haiku-5-5")
    rows = check(sentences(args.n), reword)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['accepted'] for r in rows)}/{len(rows)} accepted; read {out}")


if __name__ == "__main__":
    main()
