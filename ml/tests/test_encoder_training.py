import numpy as np
import pytest

from fairshare_ml.benchmark.reposim import Func, render_function
from fairshare_ml.encoder.contrastive import retrieval_accuracy

FUNCTIONS = [render_function(Func(i, "code", 0, 0, 2 + i % 6, var=["total", "acc", "result", "value"][i % 4])) for i in range(48)]


def test_retrieval_accuracy_is_chance_level_for_a_random_encoder():
    rng = np.random.default_rng(0)
    assert retrieval_accuracy(lambda texts: rng.normal(size=(len(texts), 16)), FUNCTIONS) < 0.2


def test_retrieval_accuracy_is_perfect_when_a_copy_matches_its_function():
    """An encoder that sees through the gaming moves (here: by looking up the original) scores 1.0."""
    from fairshare_ml.encoder.pairs import make_pairs
    pairs = make_pairs(FUNCTIONS, 0)
    key = {p["anchor"]: i for i, p in enumerate(pairs)} | {p["positive"]: i for i, p in enumerate(pairs)}
    encode = lambda texts: np.eye(len(pairs))[[key[t] for t in texts]]
    assert retrieval_accuracy(encode, FUNCTIONS, seed=0) == 1.0


def test_retrieval_accuracy_needs_two_functions():
    with pytest.raises(ValueError, match="at least 2"):
        retrieval_accuracy(lambda t: np.zeros((len(t), 2)), FUNCTIONS[:1])
    with pytest.raises(ValueError, match="at least 2"):
        retrieval_accuracy(lambda t: np.zeros((len(t), 2)), ["def broken(:", "also broken ("])


@pytest.mark.slow
def test_the_training_loop_runs_and_learns_on_a_tiny_local_model(tmp_path):
    """Mechanical check with a random 2-layer model built here (no download): loss falls, retrieval beats chance."""
    pytest.importorskip("peft")
    pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from fairshare_ml.encoder.contrastive import encode, train

    words = FUNCTIONS + ["# TODO review this", "# helper step", "# note: see docs", "# NOTE: edge case handled below"]
    words += [f"v{i}_{j}" for i in range(50) for j in range(10)]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.train_from_iterator(words, tokenizers.trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    base = tmp_path / "tiny"
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                         sep_token="[SEP]").save_pretrained(base)
    transformers.BertModel(transformers.BertConfig(vocab_size=tok.get_vocab_size(), hidden_size=64, num_hidden_layers=2,
                                                   num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)).save_pretrained(base)

    history = train(FUNCTIONS, str(tmp_path / "adapter"), base=str(base), epochs=20, batch_size=16, lr=3e-3, seed=0)
    assert len(history) == 20 and all(np.isfinite(history)) and history[-1] < history[0] - 0.3
    assert {"adapter_config.json", "adapter_model.safetensors"} <= {p.name for p in (tmp_path / "adapter").iterdir()}
    vectors = encode(FUNCTIONS[:3], str(tmp_path / "adapter"), base=str(base))
    assert vectors.shape == (3, 64) and np.isfinite(vectors).all()
    assert retrieval_accuracy(lambda t: encode(t, str(tmp_path / "adapter"), base=str(base)), FUNCTIONS, seed=1) > 5 / len(FUNCTIONS)
