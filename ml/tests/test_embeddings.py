import os

import numpy as np
import pytest

from fairshare_ml.benchmark.gaming import Record, write_history
from fairshare_ml.benchmark.reposim import simulate, write_repo
from fairshare_ml.encoder.embeddings import (
    EmbeddingCache, HashingEncoder, HFEncoder, chunk_text, embed_for_request, embed_repository, make_encoder, read_diffs,
)
from fairshare_ml.graph.graph_builder import build_graph

CODE = "def f(x):\n    total = 0\n    for i in range(x):\n        if i > 3:\n            total += i\n    return total\n"


@pytest.fixture(scope="module")
def history_repo(tmp_path_factory):
    big = "".join(f"line {i}\n" for i in range(400))
    records = [
        Record("A", "a@x.y", 1_700_000_000, "add code", {"src/a.py": CODE.encode(), "package-lock.json": b"{}\n" * 50,
                                                          "logo.png": b"\x89PNG\x00\xff\xfe\x00\x01"}),
        Record("A", "a@x.y", 1_700_001_000, "change code", {"src/a.py": CODE.replace("> 3", ">= 3").encode(), "notes.txt": big.encode()}),
        Record("B", "b@x.y", 1_700_002_000, "only generated", {"yarn.lock": b"x\n" * 30, "package-lock.json": b"{}\n" * 60}),
        Record("B", "b@x.y", 1_700_003_000, "delete code", {"src/a.py": None}),
    ]
    return str(write_history(records, tmp_path_factory.mktemp("h") / "r"))


class TestDiffs:
    def test_text_of_each_commit(self, history_repo):
        diffs = list(read_diffs(history_repo).values())
        assert len(diffs) == 4
        assert diffs[0].startswith("## src/a.py\n+def f(x):") and "package-lock" not in diffs[0] and "logo.png" not in diffs[0]
        assert "-            if i > 3:" in diffs[1] or "-        if i > 3:" in diffs[1]
        assert "+        if i >= 3:" in diffs[1] and "## notes.txt" in diffs[1]
        assert diffs[2] == ""                                              # generated files only
        assert diffs[3].startswith("## src/a.py\n-def f(x):")

    def test_no_diff_markers_or_context_leak_in(self, history_repo):
        for text in read_diffs(history_repo).values():
            assert "+++" not in text and "---" not in text and "@@" not in text

    def test_long_diffs_are_cut(self, history_repo):
        assert all(len(t) <= 500 for t in read_diffs(history_repo, max_chars=500).values())

    def test_repository_without_commits(self, tmp_path):
        from tests.helpers import init_repo
        assert read_diffs(str(init_repo(tmp_path / "e"))) == {}


class TestChunks:
    def test_sizes_and_order(self):
        text = "\n".join(f"line {i:03d}" for i in range(100))
        chunks = chunk_text(text, max_chars=100, max_chunks=50)
        assert all(len(c) <= 100 for c in chunks) and "\n".join(chunks) == text

    def test_empty_and_blank(self):
        assert chunk_text("") == [] and chunk_text("\n  \n") == []

    def test_too_many_chunks_are_sampled_evenly(self):
        text = "\n".join(f"{i:04d}" + "x" * 95 for i in range(200))
        chunks = chunk_text(text, max_chars=100, max_chunks=4)
        assert len(chunks) == 4 and chunks[0].startswith("0000") and chunks[-1].startswith("0199")

    def test_a_single_huge_line_is_cut(self):
        assert [len(c) for c in chunk_text("x" * 10_000, max_chars=100)] == [100]


class TestHashingEncoder:
    def test_shape_and_length(self):
        vectors = HashingEncoder(64).encode([CODE, "x = 1", ""])
        assert vectors.shape == (3, 64) and vectors.dtype == np.float32
        assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-5) and not vectors[2].any()

    def test_same_text_same_vector_whatever_the_batch(self):
        encoder = HashingEncoder()
        assert np.array_equal(encoder.encode([CODE])[0], encoder.encode(["other", CODE])[1])

    def test_blind_to_spacing_comments_and_renames_but_not_to_logic(self):
        encoder = HashingEncoder()
        same = [CODE.replace("total", "acc"), CODE.replace("total = 0", "total  =  0  # start"), CODE + "\n\n\n",
                CODE.replace("range(x)", "range(y)")]
        base = encoder.encode([CODE])[0]
        for variant in encoder.encode(same):
            assert variant @ base == pytest.approx(1.0, abs=1e-5)
        changed = encoder.encode([CODE.replace("if i > 3:", "while i > 3:"), CODE.replace("+=", "-=")])
        assert (changed @ base < 0.99).all()

    def test_dimension_is_the_cache_key(self):
        assert HashingEncoder(64).name != HashingEncoder(128).name


class TestCache:
    def test_round_trip(self, tmp_path):
        cache = EmbeddingCache(tmp_path / "f", HashingEncoder(8))
        assert cache.get("abc") is None
        cache.put("abc", np.arange(8))
        got = cache.get("abc")
        assert got.dtype == np.float32 and got.tolist() == list(range(8))
        assert not list((tmp_path / "f").glob("*.tmp.npy"))

    def test_another_encoder_is_refused_the_same_one_is_welcome(self, tmp_path):
        EmbeddingCache(tmp_path / "f", HashingEncoder(8))
        EmbeddingCache(tmp_path / "f", HashingEncoder(8))
        with pytest.raises(ValueError, match="holds vectors from"):
            EmbeddingCache(tmp_path / "f", HashingEncoder(16))


class CountingEncoder(HashingEncoder):
    def __init__(self):
        super().__init__(32)
        self.calls = 0
        self.texts = 0

    def encode(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return super().encode(texts)


class TestEmbedRepository:
    def test_every_commit_gets_a_vector_and_a_file(self, history_repo, tmp_path):
        vectors = embed_repository(history_repo, HashingEncoder(32), tmp_path / "c")
        assert len(vectors) == 4 and len(list((tmp_path / "c").glob("*.npy"))) == 4
        norms = [np.linalg.norm(v) for v in vectors.values()]
        assert norms[0] == pytest.approx(1.0, abs=1e-5) and norms[2] == 0.0          # generated-only commit: zeros
        assert all(v.shape == (32,) for v in vectors.values())

    def test_nothing_is_embedded_twice(self, history_repo, tmp_path):
        first = CountingEncoder()
        a = embed_repository(history_repo, first, tmp_path / "c")
        second = CountingEncoder()
        b = embed_repository(history_repo, second, tmp_path / "c")
        assert first.texts > 0 and second.calls == 0
        assert all(np.array_equal(a[k], b[k]) for k in a)

    def test_interrupted_run_continues(self, history_repo, tmp_path):
        embed_repository(history_repo, CountingEncoder(), tmp_path / "c")
        victim = sorted((tmp_path / "c").glob("*.npy"))[0]
        victim.unlink()
        resumed = CountingEncoder()
        assert len(embed_repository(history_repo, resumed, tmp_path / "c")) == 4 and resumed.texts >= 1

    def test_same_change_same_vector_different_change_different_vector(self, history_repo, tmp_path):
        vectors = list(embed_repository(history_repo, HashingEncoder(), tmp_path / "c").values())
        assert vectors[0] @ vectors[1] < 0.999 and vectors[0] @ vectors[3] < 0.999

    def test_request_layout(self, history_repo, tmp_path):
        request = {"team_id": "t_001", "repo_path": history_repo}
        embed_for_request(request, HashingEncoder(16), tmp_path)
        assert len(list((tmp_path / "t_001" / "features").glob("*.npy"))) == 4


class TestInTheGraph:
    def test_graph_carries_the_vectors(self, tmp_path):
        from fairshare_ml.benchmark.reposim import members_for
        sim = simulate(["steady", "heavy_lifter"], 3, weeks=2)
        repo = str(write_repo(sim, tmp_path / "r"))
        vectors = embed_repository(repo, HashingEncoder(), tmp_path / "c")
        graph = build_graph({"team_id": "t", "repo_path": repo, "members": members_for(sim)}, embeddings=vectors)
        assert graph.semantic.shape == (graph.num_nodes("commit"), 768)
        assert np.array_equal(graph.semantic[0], vectors[graph.node_ids["commit"][0]])

    def test_model_uses_them(self, tmp_path):
        torch = pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")
        from fairshare_ml.benchmark.reposim import members_for
        from fairshare_ml.scoring.net import FairShareNet, NetConfig
        sim = simulate(["steady", "heavy_lifter", "reviewer"], 3, weeks=2)
        repo = str(write_repo(sim, tmp_path / "r"))
        request = {"team_id": "t", "repo_path": repo, "members": members_for(sim)}
        graph = build_graph(request, embeddings=embed_repository(repo, HashingEncoder(), tmp_path / "c"))
        model = FairShareNet(NetConfig(semantic_dim=768)).eval()
        data = graph.to_heterodata()
        first = model(data)["share"]
        data["commit"].semantic = data["commit"].semantic * 0
        assert first.shape == (3,) and not torch.equal(first, model(data)["share"])


class TestHFEncoder:
    @pytest.fixture()
    def parts(self):
        torch = pytest.importorskip("torch")

        class Tokenizer:
            def __call__(self, texts, padding, truncation, max_length, return_tensors):
                lengths = [min(len(t.split()), max_length) for t in texts]
                width = max(lengths)
                ids = torch.zeros(len(texts), width, dtype=torch.long)
                mask = torch.zeros(len(texts), width, dtype=torch.long)
                for i, n in enumerate(lengths):
                    ids[i, :n], mask[i, :n] = 1, 1
                return {"input_ids": ids, "attention_mask": mask}

        class Model(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                positions = torch.arange(input_ids.shape[1]).float().repeat(input_ids.shape[0], 1)
                hidden = torch.stack([positions, positions * 0 + 1], dim=-1)          # (batch, tokens, 2)
                return type("Out", (), {"last_hidden_state": hidden})()

        return Model(), Tokenizer()

    def test_mean_pooling_ignores_padding(self, parts):
        model, tokenizer = parts
        encoder = HFEncoder(model=model, tokenizer=tokenizer, dim=2, device="cpu", batch_size=2)
        out = encoder.encode(["a b c", "a", "a b c d e"])           # 3 tokens, 1 token, 5 tokens
        assert out.shape == (3, 2) and out.dtype == np.float32
        assert out[:, 0].tolist() == [1.0, 0.0, 2.0] and out[:, 1].tolist() == [1.0, 1.0, 1.0]
        assert encoder.encode([]).shape == (0, 2) and encoder.name == "hf:microsoft/unixcoder-base"

    def test_model_needs_a_dimension(self, parts):
        with pytest.raises(ValueError, match="dim"):
            HFEncoder(model=parts[0], tokenizer=parts[1])


def test_make_encoder():
    assert make_encoder("hashing").dim == 768
    for bad in ("", "hf:", "bert", "hashing2"):
        with pytest.raises(ValueError, match="unknown encoder"):
            make_encoder(bad)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("FAIRSHARE_HF"), reason="set FAIRSHARE_HF=1 to download and run the real model")
def test_real_unixcoder_model():
    encoder = make_encoder("hf:microsoft/unixcoder-base")
    vectors = encoder.encode([CODE, CODE.replace("total", "acc"), "class A:\n    pass\n"])
    assert vectors.shape == (3, 768) and np.isfinite(vectors).all()
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    assert unit[0] @ unit[1] > unit[0] @ unit[2]                  # a rename is closer than unrelated code


@pytest.mark.slow
def test_corpus_with_vectors_trains_a_model(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from fairshare_ml.scoring.net import NetConfig, load_model
    from fairshare_ml.scoring.training import TrainConfig, train
    from fairshare_ml.scoring.training_data import build_corpus, load_example
    folders = build_corpus(tmp_path / "c", 2, seed=4, weeks=2, transforms=("T3",), encoder="hashing")
    example = load_example(folders[0])
    assert example["meta"]["encoder"] == "hashing" and example["base"].semantic.shape[1] == 768
    train(tmp_path / "c", tmp_path / "m", TrainConfig(epochs=1, batch_size=1, net=NetConfig(semantic_dim=768)), log=lambda s: None)
    assert load_model(tmp_path / "m").config.semantic_dim == 768
