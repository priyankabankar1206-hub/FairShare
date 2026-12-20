import io
import json
import urllib.error

import pytest

from fairshare_ml.benchmark.gaming import Record, write_history
from fairshare_ml.corpus import miner
from fairshare_ml.corpus.miner import (
    CORPUS_COLUMNS, Candidate, MinerConfig, RateLimited, clone_accepted, default_queries, github_search, merge_people,
    mine, read_corpus, read_log, screen_repo, write_corpus_table,
)

T0 = 1_700_000_000
TEAM = [("Ann Lee", "ann@home.org", 50), ("Bo Chen", "bo@x.y", 35), ("Cy Diaz", "cy@x.y", 25), ("Di Eng", "di@x.y", 15)]


def make_repo(tmp_path, name="repo", team=TEAM, files=12, licence="LICENSE", bots=0):
    records, i = [], 0
    for who, email, n in team:
        for _ in range(n):
            changes = {f"src/m{i % files}.py": f"x = {i}\n".encode()}
            if i == 0 and licence:
                changes[licence] = b"MIT License\n"
            records.append(Record(who, email, T0 + i * 3600, f"change {i}", changes))
            i += 1
    for _ in range(bots):
        records.append(Record("dependabot[bot]", "bot@users.noreply.github.com", T0 + i * 3600, "bump", {"deps.txt": f"{i}\n".encode()}))
        i += 1
    return str(write_history(records, tmp_path / name))


def candidate(path, name="o/r", licence="mit", **kw):
    return Candidate(name, path, licence, size_kb=100, stars=10, language="python", **kw)


class TestMergePeople:
    def test_names_and_emails_merge_and_bots_vanish(self):
        pairs = [("Ann", "a@home.org"), ("ann", "a@work.org"), ("A. Lee", "a@work.org"), ("Bo", "b@x.y"),
                 ("dependabot[bot]", "d@x.y"), ("renovate-bot", "r@x.y"), ("", "anon@x.y"), ("Bo", "b@x.y")]
        people = merge_people(pairs)
        assert [sum(p.values()) for p in people] == [3, 2, 1]
        assert set(people[0]) == {"Ann", "ann", "A. Lee"} and set(people[1]) == {"Bo"} and set(people[2]) == {"anon@x.y"}

    def test_a_placeholder_email_shared_by_many_names_does_not_merge_them(self):
        pairs = [("Ann", "none@none"), ("Bo", "none@none"), ("Cy", "none@none"), ("Ann", "none@none")]
        assert sorted(sum(p.values()) for p in merge_people(pairs)) == [1, 1, 2]
        two = [("Ann", "shared@x.y"), ("Annie", "shared@x.y")]            # only two names: still one person
        assert len(merge_people(two)) == 1

    def test_empty(self):
        assert merge_people([]) == []


class TestScreening:
    def test_a_good_team_repository_is_accepted_with_its_measurements(self, tmp_path):
        result = screen_repo(candidate(make_repo(tmp_path)))
        assert result.accepted and result.reasons == []
        m = result.metrics
        assert (m["commit_count"], m["contributors"], m["supported_files"]) == (125, 4, 12)
        assert m["top_share"] == 0.4 and m["licence_file"] == "LICENSE" and len(m["head_sha"]) == 40
        assert m["first_commit"] <= m["last_commit"]

    def test_bots_are_not_counted(self, tmp_path):
        result = screen_repo(candidate(make_repo(tmp_path, bots=40)))
        assert result.accepted and result.metrics["commit_count"] == 125

    @pytest.mark.parametrize("kwargs, text", [
        ({"team": [("A", "a@x.y", 60), ("B", "b@x.y", 30)]}, "2 contributors"),
        ({"team": [("A", "a@x.y", 90), ("B", "b@x.y", 5), ("C", "c@x.y", 5), ("D", "d@x.y", 5)]}, "wrote 86% of the commits"),
        ({"team": [("A", "a@x.y", 30), ("B", "b@x.y", 30), ("C", "c@x.y", 30)], "files": 5}, "only 5 Python"),
        ({"team": [("A", "a@x.y", 20), ("B", "b@x.y", 20), ("C", "c@x.y", 20)]}, "60 commits"),
        ({"licence": None}, "no licence file"),
        ({"team": [(f"P{i}", f"p{i}@x.y", 15) for i in range(9)]}, "9 contributors"),
    ])
    def test_rejections_say_why(self, tmp_path, kwargs, text):
        result = screen_repo(candidate(make_repo(tmp_path, **kwargs)))
        assert not result.accepted and any(text in r for r in result.reasons), result.reasons

    def test_drive_by_contributors_do_not_count(self, tmp_path):
        team = [("A", "a@x.y", 60), ("B", "b@x.y", 40), ("C", "c@x.y", 2), ("D", "d@x.y", 1)]
        result = screen_repo(candidate(make_repo(tmp_path, team=team)))
        assert not result.accepted and result.metrics["contributors"] == 2

    @pytest.mark.parametrize("kwargs, text", [({"licence": "gpl-3.0"}, "permissive"), ({"licence": ""}, "none"),
                                              ({"fork": True}, "fork"), ({"archived": True}, "archived")])
    def test_candidate_level_rejections_need_no_clone(self, kwargs, text):
        result = screen_repo(Candidate("o/r", "/does/not/exist", **{"licence": "mit", **kwargs}))
        assert not result.accepted and any(text in r for r in result.reasons) and result.metrics == {}

    def test_author_names_in_an_old_encoding_do_not_crash_the_screening(self, tmp_path):
        import subprocess
        folder = tmp_path / "latin"
        subprocess.run(["git", "init", "-q", "-b", "main", str(folder)], check=True)
        stream = bytearray()
        for i in range(120):
            who = [b"Andr\xe9 Dupont", b"Bo Chen", b"Cy Diaz"][i % 3]            # 0xE9 is not valid UTF-8
            body = f"x = {i}\n".encode()
            files = {f"src/m{i % 12}.py": body} | ({"LICENSE": b"MIT\n"} if i == 0 else {})
            stream += b"commit refs/heads/main\nauthor " + who + b" <p@x.y> " + str(T0 + i * 60).encode() + b" +0000\ncommitter " + who + \
                b" <p@x.y> " + str(T0 + i * 60).encode() + b" +0000\ndata 3\nmsg\n"
            for path, data in files.items():
                stream += f"M 100644 inline {path}\ndata {len(data)}\n".encode() + data + b"\n"
            stream += b"\n"
        subprocess.run(["git", "-C", str(folder), "fast-import", "--quiet"], input=bytes(stream), check=True)
        subprocess.run(["git", "-C", str(folder), "reset", "-q", "--hard", "main"], check=True)
        result = screen_repo(candidate(str(folder)))
        assert result.metrics["commit_count"] == 120 and "clone or read failed" not in " ".join(result.reasons)
        assert result.metrics["contributors"] == 3

    def test_a_repository_that_cannot_be_cloned_is_a_rejection_not_an_error(self, tmp_path):
        result = screen_repo(candidate(str(tmp_path / "missing")))
        assert not result.accepted and "clone or read failed" in result.reasons[0]

    def test_settings_can_be_changed_and_no_temp_folders_remain(self, tmp_path):
        repo = make_repo(tmp_path, team=[("A", "a@x.y", 30), ("B", "b@x.y", 30), ("C", "c@x.y", 20)])
        work = tmp_path / "work"
        work.mkdir()
        assert screen_repo(candidate(repo), MinerConfig(min_commits=50), workdir=str(work)).accepted
        assert not screen_repo(candidate(repo), MinerConfig(min_commits=50, licences=("apache-2.0",)), workdir=str(work)).accepted
        assert list(work.iterdir()) == []


class TestSearchLayer:
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def test_github_search_parses_items(self, monkeypatch):
        body = {"items": [{"full_name": "a/b", "clone_url": "https://x/a/b.git", "license": {"spdx_id": "MIT"}, "size": 7,
                           "stargazers_count": 3, "language": "Python", "default_branch": "dev", "fork": False, "archived": True},
                          {"full_name": "c/d", "clone_url": "u", "license": None}]}
        seen = {}
        monkeypatch.setattr(miner.urllib.request, "urlopen", lambda req, timeout: seen.setdefault("req", req) and self.Response(json.dumps(body).encode()))
        found = github_search("language:python", page=2, token="T")
        assert found[0] == Candidate("a/b", "https://x/a/b.git", "mit", 7, 3, "python", "dev", False, True) and found[1].licence == ""
        assert "page=2" in seen["req"].full_url and seen["req"].get_header("Authorization") == "Bearer T"

    def test_rate_limit_becomes_an_exception_with_the_wait(self, monkeypatch):
        def refuse(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 403, "rate", {"retry-after": "42"}, None)
        monkeypatch.setattr(miner.urllib.request, "urlopen", refuse)
        with pytest.raises(RateLimited) as info:
            github_search("q")
        assert info.value.wait == 42

    def test_other_errors_pass_through(self, monkeypatch):
        def boom(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 500, "server", {}, None)
        monkeypatch.setattr(miner.urllib.request, "urlopen", boom)
        with pytest.raises(urllib.error.HTTPError):
            github_search("q")

    def test_default_queries_cover_every_combination(self):
        queries = default_queries()
        assert len(queries) == 3 * 4 * 7 and len(set(queries)) == len(queries)
        assert all("fork:false" in q and "archived:false" in q for q in queries)
        assert any("language:java license:apache-2.0 size:300..3000" in q for q in queries)


class TestMine:
    @pytest.fixture()
    def world(self, tmp_path):
        repos = {
            "good/one": make_repo(tmp_path, "one"), "good/two": make_repo(tmp_path, "two"), "good/three": make_repo(tmp_path, "three"),
            "bad/solo": make_repo(tmp_path, "solo", team=[("A", "a@x.y", 120)]), "bad/nolicence": make_repo(tmp_path, "nl", licence=None),
        }
        found = [candidate(path, name) for name, path in repos.items()]
        found.append(Candidate("bad/gpl", repos["good/one"], "gpl-3.0"))
        calls = []

        def search(query, page, token=None):
            calls.append((query, page))
            return found if page == 1 else []
        return tmp_path / "out", search, calls, repos

    def test_decisions_log_and_table(self, world):
        out, search, calls, repos = world
        rows = mine(out, target=10, queries=["q1"], search=search, workers=2, pause=0, log=lambda s: None)
        assert [r["full_name"] for r in rows] == ["good/one", "good/two", "good/three"]
        assert [r["id"] for r in rows] == [1, 2, 3] and rows[0]["licence"] == "mit" and rows[0]["contributors"] == 4
        log = {e["candidate"]["full_name"]: e for e in read_log(out)}
        assert len(log) == 6 and log["bad/solo"]["accepted"] is False and any("wrote" in r for r in log["bad/solo"]["reasons"])
        assert "permissive" in log["bad/gpl"]["reasons"][0] and log["good/one"]["query"] == "q1" and log["good/one"]["time"]
        assert read_corpus(out) == rows or [r["full_name"] for r in read_corpus(out)] == [r["full_name"] for r in rows]
        assert list(read_corpus(out)[0]) == CORPUS_COLUMNS and isinstance(read_corpus(out)[0]["top_share"], float)

    def test_running_again_screens_nothing_twice(self, world):
        out, search, calls, _ = world
        mine(out, target=10, queries=["q1"], search=search, pause=0, log=lambda s: None)
        size = len((out / "mining_log.jsonl").read_text().splitlines())
        mine(out, target=10, queries=["q1"], search=search, pause=0, log=lambda s: None)
        assert len((out / "mining_log.jsonl").read_text().splitlines()) == size

    def test_it_stops_once_the_target_is_reached(self, world):
        out, search, calls, _ = world
        mine(out, target=2, queries=["q1", "q2", "q3"], search=search, pause=0, log=lambda s: None)
        assert {q for q, _ in calls} == {"q1"}                                   # the other queries were never asked

    def test_a_long_rate_limit_stops_the_run_and_keeps_the_progress(self, world):
        out, search, calls, _ = world
        state = {"n": 0}

        def flaky(query, page, token=None):
            state["n"] += 1
            if state["n"] == 2:
                raise RateLimited(3600)
            return search(query, page)
        rows = mine(out, target=100, queries=["q1", "q2"], search=flaky, pause=0, max_wait=60, log=lambda s: None)
        assert len(rows) == 3 and len(read_log(out)) == 6

    def test_a_short_rate_limit_is_waited_out(self, world, monkeypatch):
        out, search, calls, _ = world
        slept, state = [], {"n": 0}
        monkeypatch.setattr(miner.time, "sleep", slept.append)

        def once(query, page, token=None):
            state["n"] += 1
            if state["n"] == 1:
                raise RateLimited(5)
            return search(query, page)
        rows = mine(out, target=100, queries=["q1"], search=once, pause=0, log=lambda s: None)
        assert 6 in slept and len(rows) == 3

    def test_empty_results_move_to_the_next_query(self, tmp_path):
        rows = mine(tmp_path / "o", target=5, queries=["a", "b"], search=lambda q, p, token=None: [], pause=0, log=lambda s: None)
        assert rows == [] and (tmp_path / "o" / "corpus_repos.csv").read_text().strip().split(",") == CORPUS_COLUMNS


class TestClone:
    def test_clones_are_pinned_to_the_screened_commit(self, tmp_path):
        repo = make_repo(tmp_path, "src")
        out = tmp_path / "out"
        mine(out, target=5, queries=["q"], search=lambda q, p, token=None: [candidate(repo, "own/proj")] if p == 1 else [], pause=0, log=lambda s: None)
        pinned = read_corpus(out)[0]["head_sha"]
        newer = Record("Ann Lee", "ann@home.org", T0 + 10**7, "later", {"src/new.py": b"y = 1\n"})
        from fairshare_ml.benchmark.gaming import load_history
        write_history(load_history(repo) + [newer], tmp_path / "newer")
        # repoint the recorded clone url at a repository that has one more commit than the screened one
        table = (out / "corpus_repos.csv").read_text().replace(repo.replace("\\", "/"), str(tmp_path / "newer")).replace(repo, str(tmp_path / "newer"))
        (out / "corpus_repos.csv").write_text(table)
        messages = []
        folders = clone_accepted(out, tmp_path / "mined", log=messages.append)
        assert [f.name for f in folders] == ["own__proj"], messages
        head = miner._git("-C", str(folders[0]), "rev-parse", "HEAD").strip()
        assert head == pinned and (folders[0] / "LICENSE").exists() and not (folders[0] / "src" / "new.py").exists()

    def test_existing_clones_are_kept_and_failures_are_reported(self, tmp_path):
        out = tmp_path / "out"
        repo = make_repo(tmp_path, "src")
        mine(out, target=5, queries=["q"], search=lambda q, p, token=None: [candidate(repo, "a/b")] if p == 1 else [], pause=0, log=lambda s: None)
        first = clone_accepted(out, tmp_path / "mined", log=lambda s: None)
        marker = first[0] / "marker.txt"
        marker.write_text("x")
        assert clone_accepted(out, tmp_path / "mined", log=lambda s: None) == first and marker.exists()
        rows = read_corpus(out)
        rows[0]["clone_url"], rows[0]["full_name"] = str(tmp_path / "gone"), "x/gone"
        import csv
        with (out / "corpus_repos.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CORPUS_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        messages = []
        assert clone_accepted(out, tmp_path / "mined2", log=messages.append) == [] and "could not clone x/gone" in messages[0]


class TestMergeMetric:
    def with_merge(self, tmp_path):
        import subprocess
        repo = make_repo(tmp_path, "m")
        run = lambda *a: subprocess.run(["git", "-C", repo, "-c", "user.name=T", "-c", "user.email=t@x.y", "-c", "core.autocrlf=false", *a],
                                        check=True, capture_output=True)
        run("checkout", "-q", "-b", "feature")
        (tmp_path / "m" / "feature.txt").write_text("f\n")
        run("add", "-A")
        run("commit", "-q", "-m", "work on a branch")
        run("checkout", "-q", "main")
        (tmp_path / "m" / "main.txt").write_text("m\n")
        run("add", "-A")
        run("commit", "-q", "-m", "work on main")
        run("merge", "-q", "--no-ff", "-m", "merge feature", "feature")
        return repo

    def test_merges_are_counted_but_not_as_commits(self, tmp_path):
        result = screen_repo(candidate(self.with_merge(tmp_path)))
        assert result.metrics["merge_commits"] == 1 and result.metrics["commit_count"] == 127
        assert screen_repo(candidate(make_repo(tmp_path, "plain"))).metrics["merge_commits"] == 0

    def test_at_measures_an_older_snapshot(self, tmp_path):
        repo = self.with_merge(tmp_path)
        first = miner._git("-C", repo, "rev-list", "--max-parents=0", "HEAD").strip()
        old = screen_repo(candidate(repo), at=first)
        assert old.metrics["head_sha"] == first and old.metrics["commit_count"] == 1 and old.metrics["merge_commits"] == 0

    def test_refresh_fills_in_entries_from_an_older_log(self, tmp_path):
        repo = self.with_merge(tmp_path)
        out = tmp_path / "out"
        mine(out, target=5, queries=["q"], search=lambda q, p, token=None: [candidate(repo, "a/b")] if p == 1 else [], pause=0, log=lambda s: None)
        entries = read_log(out)
        for e in entries:                                                  # make it look like a log from before the metric existed
            del e["metrics"]["merge_commits"]
        (out / "mining_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
        write_corpus_table(out)
        assert read_corpus(out)[0]["merge_commits"] is None
        assert miner.refresh_metrics(out, log=lambda s: None) == 1
        assert read_corpus(out)[0]["merge_commits"] == 1 and read_log(out)[0]["metrics"]["merge_commits"] == 1
        assert miner.refresh_metrics(out, log=lambda s: None) == 0         # nothing left to fill in

    def test_refresh_reports_a_repository_that_disappeared(self, tmp_path):
        repo = make_repo(tmp_path, "gone")
        out = tmp_path / "out"
        mine(out, target=5, queries=["q"], search=lambda q, p, token=None: [candidate(repo, "a/b")] if p == 1 else [], pause=0, log=lambda s: None)
        entries = read_log(out)
        del entries[0]["metrics"]["merge_commits"]
        (out / "mining_log.jsonl").write_text(json.dumps(entries[0]) + "\n")
        from fairshare_ml.fsutil import remove_tree
        remove_tree(repo)
        messages = []
        assert miner.refresh_metrics(out, log=messages.append) == 0 and "could not re-measure a/b" in messages[0]
        assert "refresh_error" in read_log(out)[0]


def test_remove_tree_deletes_read_only_files_like_git_packs(tmp_path):
    import os
    import stat
    from fairshare_ml.fsutil import remove_tree
    folder = tmp_path / "repo" / ".git" / "objects" / "pack"
    folder.mkdir(parents=True)
    pack = folder / "pack-1.idx"
    pack.write_bytes(b"x")
    os.chmod(pack, stat.S_IREAD)                      # what git does to pack files (Windows then refuses to delete them)
    remove_tree(tmp_path / "repo")
    assert not (tmp_path / "repo").exists()
    remove_tree(tmp_path / "does-not-exist")          # a missing folder is fine
