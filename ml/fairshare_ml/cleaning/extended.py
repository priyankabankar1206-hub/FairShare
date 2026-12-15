"""The full feature table: Tier 1 features plus syntax-tree edits, new logic, test signal and reach."""
import pandas as pd

from fairshare_ml.cleaning.code_features import COMMIT_COLUMNS, commit_code_features, read_code_features
from fairshare_ml.cleaning.features import FEATURE_COLUMNS, extract_features
from fairshare_ml.cleaning.read_commits import FILE_CHANGE_COLUMNS, read_commits, read_file_changes
from fairshare_ml.cleaning.reach import commit_reach, import_graph, reach_by_file

EXTENDED_COLUMNS = FEATURE_COLUMNS + COMMIT_COLUMNS + ["reach"]


def extract_extended_features(repo_path: str, commits: list[dict] | None = None) -> pd.DataFrame:
    """
    One row per commit, oldest first (columns: EXTENDED_COLUMNS).

    extract_features() is unchanged and still gives the first columns. The extra ones are 0 for
    merge, bot and generated-only commits. 'reach' is the number of files importing the files the
    commit changed, in the final code.
    """
    if commits is None:
        commits = read_commits(repo_path)
    base = extract_features(repo_path, commits)
    if base.empty:
        return pd.DataFrame(columns=EXTENDED_COLUMNS)
    extra = commit_code_features(read_code_features(repo_path))
    file_changes = pd.DataFrame(read_file_changes(repo_path), columns=FILE_CHANGE_COLUMNS)
    reach = commit_reach(file_changes, reach_by_file(import_graph(repo_path)))
    out = base.join(extra, on="hash").join(reach, on="hash")
    numbers = COMMIT_COLUMNS + ["reach"]
    out[numbers] = out[numbers].fillna(0).astype(int)
    return out[EXTENDED_COLUMNS]
