import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from fairshare_ml import contract, service
from fairshare_ml.benchmark.gaming import Record, write_history
from fairshare_ml.benchmark.reposim import members_for, simulate, write_repo
from fairshare_ml.benchmark.reviews import pull_requests_for, reviews_for
from fairshare_ml.contract import AnalyzeRequest, AnalyzeResponse
from fairshare_ml.model_card import LIMITS, build_model_card, render_markdown

PROFILES = ["steady", "heavy_lifter", "reviewer", "gamer"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    sim = simulate(PROFILES, 5, weeks=4)
    repo = str(write_repo(sim, tmp_path_factory.mktemp("svc") / "repo"))
    request = {"team_id": "t1", "repo_path": repo, "members": members_for(sim), "reviews": reviews_for(sim),
               "pull_requests": pull_requests_for(sim, repo)}
    return sim, repo, request


@pytest.fixture(autouse=True)
def no_model_in_the_environment(monkeypatch):
    monkeypatch.delenv("FAIRSHARE_MODEL_DIR", raising=False)


class TestAnalyzeWithLite:
    def test_result_matches_the_contract_and_progress_is_reported(self, world):
        _, _, request = world
        ticks = []
        result = service.analyze(AnalyzeRequest.model_validate(request).model_dump(exclude_none=True), progress=lambda s, f: ticks.append((s, f)))
        AnalyzeResponse.model_validate(result)
        assert result["model_version"] == "lite-0.2" and result["team_id"] == "t1"
        fractions = [f for _, f in ticks]
        assert fractions == sorted(fractions) and fractions[0] < 0.1 and ticks[-1] == ("done", 1.0)

    def test_a_model_folder_that_is_missing_falls_back_with_a_warning(self, world, tmp_path):
        _, _, request = world
        result = service.analyze(request, model_dir=tmp_path / "missing")
        assert result["model_version"] == "lite-0.2" and "model_unavailable" in result["warnings"]
        AnalyzeResponse.model_validate(result)
        with pytest.raises(Exception):
            service.analyze(request, model_dir=tmp_path / "missing", strict=True)

    def test_the_environment_variable_selects_the_model(self, world, tmp_path, monkeypatch):
        _, _, request = world
        monkeypatch.setenv("FAIRSHARE_MODEL_DIR", str(tmp_path / "missing"))
        assert "model_unavailable" in service.analyze(request)["warnings"]

    def test_bad_requests_raise_value_error(self):
        with pytest.raises(ValueError):
            service.analyze({"team_id": "t"})


class TestModelInfoAndCard:
    def test_lite(self):
        info = service.model_info()
        assert info["kind"] == "lite" and info["available"] and "lite-0.2" in info["model_version"]

    def test_unusable_folder_is_reported_not_raised(self, tmp_path):
        info = service.model_info(tmp_path / "nope")
        assert info["kind"] == "lite" and info["problem"] and info["requested_model_dir"].endswith("nope")

    def test_card_is_honest_and_complete(self):
        card = service.model_card()
        assert card["kind"].startswith("FairShare-Lite") and card["notice"].startswith("FairShare supports a human decision")
        assert set(LIMITS) <= set(card["limits"]) and any("copies of very small functions" in l for l in card["limits"])
        assert card["validation"]["real_student_teams"].startswith("Not yet")
        text = render_markdown(card)
        assert "## Known limits" in text and "## Validation status" in text and "never a mark" in text

    def test_net_card_mentions_training_and_what_is_unmeasured(self):
        card = build_model_card({"kind": "net", "available": True, "model_version": "net-1", "model_type": "hgt", "n_train": 200, "n_val": 50, "semantic_dim": 768, "corpus": "data/corpus"})
        assert card["kind"].startswith("FairShare-Net") and card["training"]["examples_for_training"] == 200 and card["training"]["uses_code_change_vectors"]
        assert any("real student teams has not been measured" in l for l in card["limits"]) and "## Training" in render_markdown(card)


class TestCacheKey:
    def test_stable_and_sensitive(self, world, tmp_path):
        sim, repo, request = world
        key = service.cache_key(request)
        assert key == service.cache_key(copy.deepcopy(request)) and key.startswith("t1:")
        assert service.cache_key({**request, "reviews": request["reviews"][:-1]}) != key
        members = copy.deepcopy(request["members"])
        members[0]["emails"].append("extra@x.y")
        assert service.cache_key({**request, "members": members}) != key
        from fairshare_ml.benchmark.gaming import load_history
        newer = write_history(load_history(repo) + [Record("Z", "z@x.y", 2_000_000_000, "later", {"n.py": b"x\n"})], tmp_path / "newer")
        assert service.cache_key({**request, "repo_path": str(newer)}) != key

    def test_empty_repository_has_a_key(self, tmp_path):
        from tests.helpers import init_repo
        key = service.cache_key({"team_id": "t", "repo_path": str(init_repo(tmp_path / "e")), "members": [{"member_id": "a", "emails": []}]})
        assert key.startswith("t:empty:")


class TestEvidence:
    def test_items_and_unknown_member(self, world):
        _, _, request = world
        evidence = service.evidence_for(request, "m_1", max_items=3)
        assert evidence["member_id"] == "m_1" and 0 < len(evidence["items"]) <= 3 and evidence["subgraph"]["nodes"]
        assert all(item["text"] and item["facts"] and item["rank"] for item in evidence["items"])
        with pytest.raises(ValueError, match="unknown member_id"):
            service.evidence_for(request, "nobody")


class TestWeekly:
    def test_one_result_per_week_and_the_last_equals_the_full_analysis(self, world):
        _, _, request = world
        weekly = service.analyze_weekly(request)
        assert [w["week"] for w in weekly] == list(range(1, len(weekly) + 1)) and len(weekly) >= 3
        final, full = weekly[-1], service.analyze(request)
        assert [m["share"] for m in final["members"]] == pytest.approx([m["share"] for m in full["members"]], abs=1e-9)
        for week in weekly:
            AnalyzeResponse.model_validate({k: v for k, v in week.items() if k != "week"})

    def test_empty_repository(self, tmp_path):
        from tests.helpers import init_repo
        assert service.analyze_weekly({"team_id": "t", "repo_path": str(init_repo(tmp_path / "e")), "members": [{"member_id": "a", "emails": []}]}) == []


class TestGamingDemo:
    def test_a_move_that_should_change_nothing(self, world):
        _, _, request = world
        demo = service.gaming_demo(request, "T3", "m_3")
        assert demo["name"] == "Comment padding" and set(demo["share_change"]) == {"m_0", "m_1", "m_2", "m_3"}
        assert all(abs(v) < 0.01 for v in demo["share_change"].values())
        AnalyzeResponse.model_validate(demo["before"])
        AnalyzeResponse.model_validate(demo["after"])

    def test_moves_are_listed_for_the_app(self):
        assert [m["id"] for m in service.GAMING_MOVES] == [f"T{i}" for i in range(1, 9)]
        assert next(m for m in service.GAMING_MOVES if m["id"] == "T2")["needs"] == "black"

    @pytest.mark.parametrize("move, member, text", [("T9", "m_0", "unknown move"), ("T3", "ghost", "unknown member_id")])
    def test_bad_arguments(self, world, move, member, text):
        _, _, request = world
        with pytest.raises(ValueError, match=text):
            service.gaming_demo(request, move, member)

    def test_a_member_without_commits_and_a_move_that_cannot_apply(self, tmp_path):
        repo = str(write_history([Record("A", "a@x.y", 1_700_000_000, "one line", {"f.py": b"x = 1\n"})], tmp_path / "r"))
        request = {"team_id": "t", "repo_path": repo, "members": [{"member_id": "a", "emails": ["a@x.y"]}, {"member_id": "b", "emails": ["b@x.y"]}]}
        with pytest.raises(ValueError, match="has no commit on the main line"):
            service.gaming_demo(request, "T3", "b")
        with pytest.raises(ValueError, match="cannot change anything here"):
            service.gaming_demo(request, "T1", "a")


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from fairshare_ml.scoring.net import FairShareNet, NetConfig, save_model
    folder = tmp_path_factory.mktemp("models")
    save_model(FairShareNet().eval(), folder / "plain", {"model_version": "net-test", "n_train": 10, "n_val": 2, "corpus": "data/corpus"})
    save_model(FairShareNet(NetConfig(semantic_dim=768)).eval(), folder / "vectors", {"model_version": "net-vec"})
    return folder


class TestTrainedModelPath:
    def test_the_net_replaces_the_scores_and_keeps_everything_else(self, world, model_dir):
        _, _, request = world
        lite, net = service.analyze(request), service.analyze(request, model_dir=model_dir / "plain")
        AnalyzeResponse.model_validate(net)
        assert net["model_version"] == "net-test" and "model_unavailable" not in net["warnings"]
        assert [m["member_id"] for m in net["members"]] == [m["member_id"] for m in lite["members"]]
        assert [m["flags"] for m in net["members"]] == [m["flags"] for m in lite["members"]]
        assert [m["evidence"] for m in net["members"]] == [m["evidence"] for m in lite["members"]]
        assert [m["share"] for m in net["members"]] != [m["share"] for m in lite["members"]] and net["as_of"] == lite["as_of"]
        assert net["imbalance"]["label"] in ("balanced", "watch", "at risk")

    def test_progress_and_model_info_and_cache_key(self, world, model_dir):
        _, _, request = world
        ticks = []
        service.analyze(request, model_dir=model_dir / "plain", progress=lambda s, f: ticks.append((s, f)))
        assert [f for _, f in ticks] == sorted(f for _, f in ticks) and ticks[-1] == ("done", 1.0) and any(s == "model" for s, _ in ticks)
        info = service.model_info(model_dir / "plain")
        assert info["kind"] == "net" and info["model_version"] == "net-test" and info["n_train"] == 10 and info["semantic_dim"] == 0
        assert service.cache_key(request, model_dir / "plain") != service.cache_key(request)
        assert service.model_card(model_dir / "plain")["kind"].startswith("FairShare-Net")

    def test_a_model_loaded_once_is_reused(self, model_dir):
        assert service._load(model_dir / "plain")[0] is service._load(model_dir / "plain")[0]

    def test_a_model_that_needs_vectors_needs_an_encoder(self, world, model_dir, tmp_path):
        _, _, request = world
        fallback = service.analyze(request, model_dir=model_dir / "vectors")
        assert fallback["model_version"] == "lite-0.2" and "model_unavailable" in fallback["warnings"]
        with pytest.raises(ValueError, match="pass encoder"):
            service.analyze(request, model_dir=model_dir / "vectors", strict=True)
        net = service.analyze(request, model_dir=model_dir / "vectors", encoder="hashing", data_dir=tmp_path)
        assert net["model_version"] == "net-vec" and (tmp_path / "t1" / "features" / "encoder.json").exists()

    def test_not_enough_data_is_returned_as_lite_says(self, model_dir, tmp_path):
        repo = str(write_history([Record("A", "a@x.y", 1_700_000_000, "one", {"f.py": b"x = 1\n"})], tmp_path / "r"))
        result = service.analyze({"team_id": "t", "repo_path": repo, "members": [{"member_id": "a", "emails": ["a@x.y"]}]}, model_dir=model_dir / "plain")
        assert "insufficient_data" in result["warnings"] and result["members"][0]["share"] == 0


class TestContract:
    def good(self):
        return {"team_id": "t", "repo_path": "/r", "members": [{"member_id": "a", "emails": ["A@x.y"]}, {"member_id": "b", "emails": ["b@x.y"]}]}

    def test_requests(self):
        request = AnalyzeRequest.model_validate({**self.good(), "repo_url": "https://x", "week_number": 3, "extra_parameters": {}})
        assert request.model_extra["week_number"] == 3
        for bad in ({**self.good(), "team_id": ""}, {**self.good(), "members": []},
                    {**self.good(), "members": [{"member_id": "a", "emails": []}, {"member_id": "a", "emails": []}]},
                    {**self.good(), "members": [{"member_id": "a", "emails": ["x@y.z"]}, {"member_id": "b", "emails": ["X@y.z"]}]},
                    {**self.good(), "reviews": [{"pr": 1, "reviewer": "a", "author": "b", "comments": -1, "state": "x"}]}):
            with pytest.raises(ValidationError):
                AnalyzeRequest.model_validate(bad)

    def test_what_the_contract_accepts_the_service_accepts(self, world):
        _, _, request = world
        assert AnalyzeRequest.model_validate(request).model_dump(exclude_none=True)["members"] == request["members"]

    def response(self):
        facets = {k: 0.5 for k in contract.FACET_NAMES}
        member = lambda i, s: {"member_id": i, "share": s, "facets": facets, "flags": [], "evidence": [{"commit": "abc1234", "reason": "r"}]}
        return {"team_id": "t", "model_version": "v", "as_of": "2026-01-01", "members": [member("a", 0.5), member("b", 0.5)],
                "imbalance": {"gini": 0.0, "label": "balanced"}, "warnings": []}

    def test_responses(self):
        AnalyzeResponse.model_validate(self.response())
        for change in (lambda r: r["members"][0].update(share=0.9), lambda r: r["members"][0]["flags"].append("made_up"),
                       lambda r: r["imbalance"].update(label="fine"), lambda r: r["members"][0]["facets"].pop("docs"),
                       lambda r: r["members"][0].update(share=1.5)):
            bad = copy.deepcopy(self.response())
            change(bad)
            with pytest.raises(ValidationError):
                AnalyzeResponse.model_validate(bad)
        empty = self.response()
        empty["warnings"] = ["insufficient_data"]
        with pytest.raises(ValidationError):
            AnalyzeResponse.model_validate(empty)
        for member in empty["members"]:
            member["share"] = 0.0
        AnalyzeResponse.model_validate(empty)

    def test_the_schema_files_are_up_to_date(self):
        folder = Path(__file__).resolve().parents[1] / "schemas"
        for name, schema in contract.schemas().items():
            assert json.loads((folder / f"{name}.schema.json").read_text()) == schema, f"run: python -m fairshare_ml.contract schemas  ({name})"
