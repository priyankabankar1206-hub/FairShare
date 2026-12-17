"""
Code-change embeddings, computed once and cached (section 5.3, 'semantic vector').

Every commit's diff is turned into text, cut into chunks, embedded by an encoder, averaged, and
saved as  <cache_dir>/<sha>.npy  (the plan's data/{team_id}/features/{sha}.npy). Training reads these
thousands of times, so nothing is ever embedded twice.

    encoder = make_encoder("hf:microsoft/unixcoder-base")     # real model, run once, needs transformers
    vectors = embed_repository("repo", encoder, "data/t_001/features")     # {sha: vector}
    graph = build_graph(request, embeddings=vectors)                       # graph.semantic is filled

Encoders: any object with  .name (text), .dim (int) and  .encode(list of texts) -> array (n, dim).
  HFEncoder       a frozen Hugging Face code model (UniXcoder, CodeBERT), mean-pooled
  HashingEncoder  deterministic, no model and no download: hashes syntax tokens. For tests and
                  offline runs only; it is NOT a learned model and must not be reported as one.

Stored vectors have length 1 (L2). A commit whose diff has nothing to embed (only generated or
binary files) gets the zero vector. A cache folder remembers which encoder made it (encoder.json)
and refuses to be mixed with another.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from fairshare_ml.cleaning.hygiene import is_generated_path

MAX_COMMIT_CHARS = 20_000  # diff text kept per commit
CHUNK_CHARS = 1_800        # about 500 tokens: what one encoder call reads
MAX_CHUNKS = 8


# ------------------------------------------------------------------------------ diffs as text

def read_diffs(repo_path: str, max_chars: int = MAX_COMMIT_CHARS) -> dict[str, str]:
    """
    {commit hash: text of its changes}, oldest first, merge commits left out.

    The text holds, for each changed non-generated text file, a line  '## <path>'  followed by the
    changed lines (prefixed + and -, no context). Binary files are skipped. At most max_chars
    characters are kept per commit. Commits with no usable change map to ''.
    """
    process = subprocess.Popen(
        ["git", "-C", repo_path, "-c", "core.quotepath=false", "log", "--no-merges", "--reverse", "-p", "-U0",
         "--no-color", "--no-ext-diff", "--format=@@@COMMIT %H"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    diffs: dict[str, list] = {}
    sha, keep, size = None, False, 0
    for raw in process.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("@@@COMMIT "):
            sha, keep, size = line[10:], False, 0
            diffs[sha] = []
        elif sha is None:
            continue
        elif line.startswith("diff --git "):
            path = line.split(" b/", 1)[-1] if " b/" in line else ""
            keep = bool(path) and not is_generated_path(path)
            if keep and size < max_chars:
                diffs[sha].append(f"## {path}")
        elif line.startswith("Binary files"):
            keep = False
            if diffs[sha] and diffs[sha][-1].startswith("## "):
                diffs[sha].pop()
        elif keep and size < max_chars and line[:1] in "+-" and not line.startswith(("+++", "---")):
            diffs[sha].append(line)
            size += len(line) + 1
    process.wait()
    out = {}
    for commit, lines in diffs.items():
        body = [l for l in lines if not l.startswith("## ")]
        out[commit] = "\n".join(lines)[:max_chars] if body else ""
    return out


def chunk_text(text: str, max_chars: int = CHUNK_CHARS, max_chunks: int = MAX_CHUNKS) -> list[str]:
    """
    Split text at line breaks into chunks of at most max_chars (a single longer line is cut).
    More than max_chunks chunks: keep max_chunks of them, evenly spread over the diff.
    """
    chunks, current, size = [], [], 0
    for line in text.split("\n"):
        line = line[:max_chars]
        if current and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current and any(l.strip() for l in current):
        chunks.append("\n".join(current))
    if len(chunks) > max_chunks:
        picks = np.linspace(0, len(chunks) - 1, max_chunks).round().astype(int)
        chunks = [chunks[i] for i in picks]
    return chunks


# --------------------------------------------------------------------------------- encoders

class HashingEncoder:
    """
    Deterministic stand-in encoder: signed hashing of syntax tokens and token pairs.

    Names, numbers, strings and comments are replaced by placeholders, so whitespace changes,
    comments and consistent renames do not move the vector, while real changes in structure do.
    """

    TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|\"[^\"\n]*\"|'[^'\n]*'|[^\sA-Za-z0-9_]")
    KEYWORDS = frozenset(
        "def class return if elif else for while try except finally with as import from lambda yield raise assert pass "
        "break continue and or not in is None True False function const let var new throw switch case default do catch "
        "public private protected static void int boolean this super extends implements interface enum null".split()
    )

    def __init__(self, dim: int = 768):
        self.name, self.dim = f"hashing-structure-v1-{dim}", dim

    def _tokens(self, text: str) -> list[str]:
        text = re.sub(r"(#|//).*", "", text)  # comments (inside diff lines too)
        out = []
        for token in self.TOKEN.findall(text):
            if token[0] in "\"'":
                out.append("STR")
            elif token[0].isdigit():
                out.append("NUM")
            elif token[0].isalpha() or token[0] == "_":
                out.append(token if token in self.KEYWORDS else "ID")
            else:
                out.append(token)
        return out

    def _slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "little")
        return number % self.dim, 1.0 if (number >> 63) & 1 else -1.0

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = self._tokens(text)
            for feature in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
                slot, sign = self._slot(feature)
                out[row, slot] += sign
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class HFEncoder:
    """
    A frozen Hugging Face code model with mean pooling over the real (non-padding) tokens.

    HFEncoder("microsoft/unixcoder-base")  or  HFEncoder("microsoft/codebert-base")  downloads the
    model the first time (needs transformers and torch). model= and tokenizer= can be passed instead
    (for tests); then dim must be given too.
    """

    def __init__(self, model_name: str = "microsoft/unixcoder-base", max_length: int = 512, batch_size: int = 16,
                 model=None, tokenizer=None, dim: int | None = None, device: str | None = None):
        import torch

        self.torch = torch
        self.name, self.max_length, self.batch_size = f"hf:{model_name}", max_length, batch_size
        if model is None:
            from transformers import AutoModel, AutoTokenizer
            tokenizer, model = AutoTokenizer.from_pretrained(model_name), AutoModel.from_pretrained(model_name)
            dim = dim or model.config.hidden_size
        elif dim is None:
            raise ValueError("pass dim= together with model=")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer, self.model, self.dim = tokenizer, model.to(self.device).eval(), dim

    def encode(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(texts[start:start + self.batch_size], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                out.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.dim), dtype=np.float32)


def make_encoder(spec: str):
    """'hashing' or 'hf:<model name>' (for example 'hf:microsoft/unixcoder-base')."""
    if spec == "hashing":
        return HashingEncoder()
    if spec.startswith("hf:") and len(spec) > 3:
        return HFEncoder(spec[3:])
    raise ValueError(f"unknown encoder {spec!r}; use 'hashing' or 'hf:<model name>'")


# ------------------------------------------------------------------------------------- cache

class EmbeddingCache:
    """Folder of <sha>.npy vectors made by one encoder (recorded in encoder.json)."""

    def __init__(self, directory, encoder):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        info = {"name": encoder.name, "dim": int(encoder.dim)}
        marker = self.directory / "encoder.json"
        if marker.exists():
            existing = json.loads(marker.read_text())
            if existing != info:
                raise ValueError(f"{self.directory} holds vectors from {existing['name']} (dim {existing['dim']}), "
                                 f"not {info['name']} (dim {info['dim']}); delete it or use another folder")
        else:
            marker.write_text(json.dumps(info))
        self.dim = info["dim"]

    def get(self, sha: str):
        path = self.directory / f"{sha}.npy"
        return np.load(path) if path.exists() else None

    def put(self, sha: str, vector: np.ndarray) -> None:
        temp = self.directory / f"{sha}.tmp.npy"
        np.save(temp, np.asarray(vector, dtype=np.float32))
        temp.replace(self.directory / f"{sha}.npy")  # a half-written file is never seen


def embed_repository(repo_path: str, encoder, cache_dir, max_chunks: int = MAX_CHUNKS, log=None) -> dict[str, np.ndarray]:
    """
    {commit hash: vector} for every non-merge commit, computing only what is not cached yet.

    A commit's vector is the mean of its chunk vectors, scaled to length 1 (zero if there is
    nothing to embed). Safe to interrupt and run again.
    """
    cache = EmbeddingCache(cache_dir, encoder)
    vectors: dict[str, np.ndarray] = {}
    todo: dict[str, list[str]] = {}
    for sha, text in read_diffs(repo_path).items():
        cached = cache.get(sha)
        if cached is not None:
            vectors[sha] = cached
        else:
            todo[sha] = chunk_text(text, max_chunks=max_chunks)
    flat = [(sha, chunk) for sha, chunks in todo.items() for chunk in chunks]
    if log:
        log(f"embedding {len(todo)} commits ({len(flat)} chunks), {len(vectors)} cached")
    encoded = encoder.encode([chunk for _, chunk in flat]) if flat else np.zeros((0, encoder.dim), dtype=np.float32)
    position = 0
    for sha, chunks in todo.items():
        if chunks:
            mean = encoded[position:position + len(chunks)].mean(axis=0)
            norm = np.linalg.norm(mean)
            vector = (mean / norm if norm else mean).astype(np.float32)
        else:
            vector = np.zeros(encoder.dim, dtype=np.float32)
        position += len(chunks)
        cache.put(sha, vector)
        vectors[sha] = vector
    return vectors


def embed_for_request(request: dict, encoder, data_dir="data", log=None) -> dict[str, np.ndarray]:
    """embed_repository for a request, cached in <data_dir>/<team_id>/features (the plan's layout)."""
    return embed_repository(request["repo_path"], encoder, Path(data_dir) / request["team_id"] / "features", log=log)
