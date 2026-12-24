# FairShare model card

**Model:** FairShare-Lite (rule-based) (lite-0.1 / lite-0.2 (with reviews))

> FairShare supports a human decision. A score is never a mark, and every score comes with an explanation a person can check.

## Purpose
Estimate each team member's share of the team's software contribution, with a reason for every score and an early warning when work is becoming unbalanced.

## Inputs
- The Git history of the team's repository (read-only)
- Optionally: pull requests, reviews and issues from the GitHub API
- The list of team members and their e-mail addresses

## How scores are made
- The history is cleaned: merge commits, bots, generated or vendored files, commits that only change whitespace, comments or names, and copied functions are set aside and shown openly as flags.
- Each remaining commit is described by how much the complexity of the code changed and how much of what it wrote still exists in the final code (git blame, looking through formatting and renaming commits).
- A person's points are the sum of those, plus points for tests and documentation, and, when review data is available, for reviews they wrote and for working with teammates.
- Shares are each person's part of the team's total points.

## Outputs
- A share per member (adding up to 1)
- Five facet scores
- Flags shown openly (duplicated code, generated files, whitespace-or-rename-only commits, split commits, rubber-stamp reviews)
- The commits and reviews that matter most, each with a plain reason
- A team imbalance label

## Known limits
- Non-code work (design, meetings, project management, mentoring) is not measured automatically; it can only enter through the manual log with an evidence link.
- Code written by an AI assistant can look like real work and is not detected.
- Pair programming or one person committing for two is credited to the committer.
- Work in other languages than Python, Java, JavaScript and TypeScript is only counted as lines, not as complexity.
- Commits that sit on side branches of a pull-request-merge workflow are credited as the merge commit by whoever merged it; squash or rebase workflows are credited correctly.
- Identity: commits are matched to people by e-mail address; an unlisted address is reported as 'unmapped_authors' and ignored.
- Small teams and short projects give noisy shares: with fewer than 2 counted commits no score is given ('insufficient_data').
- The imbalance labels (balanced, watch, at risk) use placeholder thresholds (Gini 0.25 and 0.40) that have not been calibrated on real teams.
- Git history and peer ratings disagree in earlier studies, so a score should be read as evidence about the repository, not as a measure of effort or ability.
- FairShare-Lite counts unused code and copies of very small functions as work; the trained model is meant to remove this weakness.

## Validation status
- **real student teams:** Not yet. The scores have not been compared with peer ratings or instructor judgements of real teams.
- **simulated teams:** Tested on simulated teams with known effort (RepoSim) and on a few open-source repositories as smoke checks.
- **gaming tests:** FairShare-Lite was tested against eight gaming moves on a simulated team. Splitting commits, comment padding, renaming, committing generated files and committing then reverting left the gamer's share unchanged (within 0.01). Dumping unused code raised it by about 0.19 and copying files by about 0.13: these two are known weaknesses of Lite.
