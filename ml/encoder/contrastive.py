"""
Contrastive code-change encoder (Tier 3, section 5.11). NEEDS torch + transformers + peft.

Fine-tunes a small code transformer with LoRA so that a function and its gaming-transformed
copy get nearby vectors and different functions get distant ones (InfoNCE loss, SimCSE style).
Hard negatives are the same function with one condition flipped.

    from fairshare_ml.encoder.contrastive import train
    train(functions, "models/encoder-0.1", base="microsoft/unixcoder-base", epochs=3)

Then `encode(texts, "models/encoder-0.1")` gives the vectors to use in place of the frozen
768-number summary (ablation in the paper). Run on a free Colab/Kaggle GPU.
"""
from fairshare_ml.encoder.pairs import make_pairs


def info_nce(anchor, positive, hard_negative=None, temperature: float = 0.05):
    """
    InfoNCE loss on L2-normalised vectors (tensors, batch x dim).
    Each anchor must be closest to its own positive; all other positives (and the optional
    hard negatives) in the batch are negatives. Returns a scalar tensor.
    """
    import torch
    import torch.nn.functional as F

    a, p = F.normalize(anchor, dim=-1), F.normalize(positive, dim=-1)
    logits = a @ p.T
    if hard_negative is not None:
        logits = torch.cat([logits, a @ F.normalize(hard_negative, dim=-1).T], dim=1)
    return F.cross_entropy(logits / temperature, torch.arange(len(a), device=a.device))


def _embed(model, tokenizer, texts, device, max_len=256):
    import torch

    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1)  # mean pooling


def train(functions: list[str], out_dir: str, base: str = "microsoft/unixcoder-base",
          epochs: int = 3, batch_size: int = 16, lr: float = 2e-4, seed: int = 0) -> None:
    """Fine-tune with LoRA and save the adapter to out_dir."""
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = get_peft_model(
        AutoModel.from_pretrained(base),
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["query", "value"]),
    ).to(device)
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    for epoch in range(epochs):
        pairs = make_pairs(functions, seed + epoch)  # fresh transforms every epoch
        random.Random(seed + epoch).shuffle(pairs)
        model.train()
        for i in range(0, len(pairs) - batch_size + 1, batch_size):
            chunk = pairs[i:i + batch_size]
            hard = [c for c in chunk if c["hard_negative"]]
            a = _embed(model, tokenizer, [c["anchor"] for c in chunk], device)
            p = _embed(model, tokenizer, [c["positive"] for c in chunk], device)
            n = _embed(model, tokenizer, [c["hard_negative"] for c in hard], device) if hard else None
            loss = info_nce(a, p, n)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        print(f"epoch {epoch + 1}: last loss {loss.item():.4f}")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def encode(texts: list[str], adapter_dir: str, base: str = "microsoft/unixcoder-base"):
    """Vectors (numpy, n x 768) for code texts from a trained adapter."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    model = PeftModel.from_pretrained(AutoModel.from_pretrained(base), adapter_dir).eval()
    with torch.no_grad():
        return _embed(model, tokenizer, texts, "cpu").numpy()
