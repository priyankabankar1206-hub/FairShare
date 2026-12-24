"""Turn a real repository's history into team members (used by run_baselines.py and the mined-corpus tools)."""
from collections import Counter, defaultdict

from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.corpus.miner import BOT, merge_people


def members_from_history(repo: str, top: int = 8) -> list[dict]:
    """
    The `top` biggest authors of a repository as request members [{'member_id', 'emails'}].

    People are merged by name and e-mail (see miner.merge_people; bots are left out). member_id is
    the person's most common name. Every e-mail goes to exactly ONE member (the person who used it
    most), so the result is always a valid request; commits whose e-mail was given to someone else
    stay unmapped and are ignored by the scoring. This is a quick identity guess for real histories,
    not the product's identity mapping.
    """
    pairs = []
    for commit in read_commits(repo):
        name, email = (commit["author_name"] or "").strip(), (commit["author_email"] or "").strip().lower()
        if (name or email) and not BOT.search(f"{name} {email}"):
            pairs.append((name, email))
    people = merge_people(pairs)
    person_of = {key: i for i, counter in enumerate(people) for key in counter}
    email_use: dict[str, Counter] = defaultdict(Counter)
    for name, email in pairs:
        if email:
            email_use[email][person_of[name or email]] += 1
    emails_of: dict[int, list] = defaultdict(list)
    for email, uses in email_use.items():
        emails_of[uses.most_common(1)[0][0]].append(email)
    members = []
    for i, counter in enumerate(people):
        if emails_of[i]:
            members.append({"member_id": counter.most_common(1)[0][0], "emails": sorted(emails_of[i])})
        if len(members) == top:
            break
    return members
