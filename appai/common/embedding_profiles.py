"""The embedding models the index may use, each pinned to exact files.

What: one Profile per model: revision, file hashes, vector size, token limit, text prefixes and search cutoff.
Why: passages and queries must use the same model and prefixes. A mismatch raises no error; it only makes search worse.
How: imported by the chunk, embed, index and search steps; no command of its own. To try another model, add a Profile
here, put its files in <models folder>/<name>, and run the pipeline with --profile <name>; search then offers it.
Inputs: verify_model() reads the files of a local model folder.
Outputs: PROFILES.
Side effects: reads local files only. No network, no downloads.
"""

import hashlib
import os
from dataclasses import dataclass

ONNX, SENTENCE_TRANSFORMERS = "onnx", "sentence-transformers"


@dataclass(frozen=True)
class Profile:
    """One embedding model. `files` maps a file in the model folder to its SHA-256."""

    name: str
    repo: str
    revision: str
    license: str
    runtime: str
    dims: int
    max_tokens: int          # tokens of one text, with prefix and special tokens
    passage_prefix: str
    query_prefix: str
    files: dict[str, str]
    packages: tuple[str, ...]  # their versions are recorded with the vectors
    # Lowest cosine score search keeps. Scores of different models can't be compared, so each model has its own,
    # measured on its own results (docs/retrieval.md). None: not measured yet, so search doesn't offer the model.
    min_score: float | None = None


# e5-small's cutoff is provisional and a weak filter: its off-topic scores overlap its on-topic ones.
# e5-small uses the full-size ONNX file: the int8 file's vectors change with the batch they are in (measured
# 2026-11-30, cosine down to 0.9961), the full-size file's do not.
PROFILES = {profile.name: profile for profile in (
    Profile(
        name="e5-small", repo="intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        license="mit", runtime=ONNX, dims=384, max_tokens=512, passage_prefix="passage: ", query_prefix="query: ",
        files={"model.fp32.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
               "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"},
        packages=("onnxruntime",), min_score=0.84),
    # English only; kept as the prototype's baseline.
    Profile(
        name="mpnet", repo="sentence-transformers/all-mpnet-base-v2",
        revision="e8c3b32edf5434bc2275fc9bab85f82640a19130", license="apache-2.0", runtime=SENTENCE_TRANSFORMERS,
        dims=768, max_tokens=384, passage_prefix="", query_prefix="",
        files={"model.safetensors": "78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658",
               "config.json": "d46a3e04ded82bba22528424480697d394eeda6a27484e08c5bb2bdf5906cfa0",
               "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
               "sentence_bert_config.json": "cabfacded9272091a06ff595a46ef027a76ddf4ac9e77d0fcf11c605748f1667",
               "1_Pooling/config.json": "a37f83ada23e7887be6b88f4998927dbeac0038af301553c7cd5461413bf1a56",
               "tokenizer.json": "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842",
               "tokenizer_config.json": "67f2ff7e223518e729869bb3a70f0caf8368fe549383fc11cfe2dfb42fffc268",
               "special_tokens_map.json": "9ef40e9c160511bf3f46ceb71f1471dafa1e9473d5120bb816c36b2efa75f8ba"},
        packages=("langchain-huggingface", "sentence-transformers", "transformers", "torch"), min_score=0.40),
)}


def sha256_file(path: str) -> str:
    """SHA-256 of a file, read in blocks (model files are hundreds of MB)."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_model(profile: Profile, model_dir: str) -> None:
    """Checks every pinned file of the model.

    Raises:
        ValueError: a file differs from the pinned one.
        OSError: a file is missing.
    """
    for name, expected in profile.files.items():
        found = sha256_file(os.path.join(model_dir, name))
        if found != expected:
            raise ValueError(f"{name} in {model_dir} is not the pinned {profile.name} file: "
                             f"sha256 {found[:12]}, expected {expected[:12]}")
