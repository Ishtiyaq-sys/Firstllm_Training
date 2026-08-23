"""
=============================================================================
dataset_builder.py -- Dataset construction pipeline for MiniGPT
=============================================================================

Builds clean, deduplicated, tokenized `train.txt` / `val.txt` (+ optional
`test.txt`) files ready to drop next to `main.py` for MiniGPT training.

Pipeline stages (all modular, all independently testable):

    1. DOWNLOAD   -- pull raw text from one or more corpora
    2. CLEAN      -- strip HTML, normalize unicode, drop control chars
    3. FILTER     -- language filter + heuristic quality filter
    4. DEDUPE     -- exact dedup (hash) + optional near-dup (MinHash/LSH)
    5. SPLIT      -- shuffle + train/val/test split
    6. TOKENIZE   -- character tokenizer and/or byte-level BPE tokenizer
    7. STATS      -- vocab stats, corpus stats, sequence-length analysis
    8. SAVE       -- train.txt, val.txt, test.txt, tokenizer files, stats.json

Every external dependency beyond the Python standard library is OPTIONAL.
The script degrades gracefully (with a clear warning) when a package isn't
installed, rather than crashing, so the pipeline always at least runs on
whatever sources it can with the standard library alone.

SUPPORTED SOURCES
------------------
    tinystories   -- HuggingFace `roneneldan/TinyStories`         (needs `datasets`)
    wikitext2     -- HuggingFace `wikitext` (wikitext-2-raw-v1)   (needs `datasets`)
    wikitext103   -- HuggingFace `wikitext` (wikitext-103-raw-v1) (needs `datasets`)
    gutenberg     -- Project Gutenberg plain-text books           (needs `requests`)
    public_domain -- alias for `gutenberg` with a curated ID list (needs `requests`)
    openwebtext   -- HuggingFace `Skylion007/openwebtext` [OPTIONAL, large] (needs `datasets`)
    codeparrot    -- HuggingFace `codeparrot/codeparrot-clean-valid` [OPTIONAL] (needs `datasets`)
    the_stack     -- HuggingFace `bigcode/the-stack` [OPTIONAL, gated]     (needs `datasets`)
    python_docs   -- official CPython docs, plain-text archive     (needs `requests`)
    man_pages     -- local Linux man pages via the `man` binary    (needs `man` on PATH)

USAGE
-----
    python dataset_builder.py build --sources tinystories wikitext2 gutenberg \\
        --output-dir ./data --tokenizer bpe --vocab-size 8000

    python dataset_builder.py stats --data-dir ./data

    python dataset_builder.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
import statistics
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# -----------------------------------------------------------------------------
# Optional third-party dependencies. Each is imported defensively so the
# script never crashes on import -- it only loses the features that need it.
# -----------------------------------------------------------------------------
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

try:
    import ftfy
    HAS_FTFY = True
except ImportError:
    HAS_FTFY = False

try:
    from langdetect import detect as _langdetect_detect, DetectorFactory
    DetectorFactory.seed = 0  # deterministic langdetect
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

try:
    from datasets import load_dataset  # HuggingFace `datasets`
    HAS_HF_DATASETS = True
except ImportError:
    HAS_HF_DATASETS = False

try:
    from tokenizers import ByteLevelBPETokenizer
    HAS_HF_TOKENIZERS = True
except ImportError:
    HAS_HF_TOKENIZERS = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

    def tqdm(iterable, **kwargs):  # minimal fallback so call sites don't branch
        return iterable


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dataset_builder")


def _warn_missing(pkg: str, feature: str) -> None:
    log.warning(f"'{pkg}' is not installed -- {feature} will be skipped/degraded. "
                f"Install with: pip install {pkg}")


# =============================================================================
# SECTION 1: CONFIGURATION
# =============================================================================

ALL_SOURCES = (
    "tinystories", "wikitext2", "wikitext103", "gutenberg", "public_domain",
    "openwebtext", "codeparrot", "the_stack", "python_docs", "man_pages",
)
OPTIONAL_SOURCES = {"openwebtext", "codeparrot", "the_stack"}

# A small curated list of classic, unambiguously public-domain Gutenberg
# book IDs used by both `gutenberg` and `public_domain` sources when the
# user doesn't supply their own --gutenberg-ids list.
DEFAULT_GUTENBERG_IDS = [
    1342,   # Pride and Prejudice
    84,     # Frankenstein
    11,     # Alice's Adventures in Wonderland
    1661,   # The Adventures of Sherlock Holmes
    98,     # A Tale of Two Cities
    2701,   # Moby Dick
    76,     # Adventures of Huckleberry Finn
    1080,   # A Modest Proposal
    46,     # A Christmas Carol
    345,    # Dracula
    174,    # The Picture of Dorian Gray
    2600,   # War and Peace
    1400,   # Great Expectations
    5200,   # Metamorphosis
    43,     # Dr Jekyll and Mr Hyde
]


@dataclass
class BuildConfig:
    # ---- sources ------------------------------------------------------------
    sources: List[str] = field(default_factory=lambda: ["tinystories", "wikitext2"])
    max_docs_per_source: Optional[int] = None
    gutenberg_ids: List[int] = field(default_factory=lambda: list(DEFAULT_GUTENBERG_IDS))

    # ---- cleaning / filtering ------------------------------------------------
    min_doc_chars: int = 200
    max_doc_chars: int = 200_000
    target_language: str = "en"
    language_filter_enabled: bool = True
    quality_filter_enabled: bool = True
    dedup_enabled: bool = True
    near_dedup_enabled: bool = True

    # ---- split ----------------------------------------------------------------
    val_ratio: float = 0.05
    test_ratio: float = 0.0
    seed: int = 1337

    # ---- tokenizer --------------------------------------------------------------
    tokenizer_type: str = "char"      # "char" | "bpe" | "both"
    bpe_vocab_size: int = 8000

    # ---- output -----------------------------------------------------------------
    output_dir: str = "./data"
    cache_dir: str = "./data/_raw_cache"


# =============================================================================
# SECTION 2: DOCUMENT MODEL
# =============================================================================

@dataclass
class Document:
    """A single unit of raw text plus lightweight provenance metadata."""
    text: str
    source: str
    doc_id: str = ""


# =============================================================================
# SECTION 3: DOWNLOADERS
# =============================================================================
# Each downloader is a generator: `Iterator[Document]`. This keeps memory
# bounded even for very large corpora (openwebtext, the_stack) since callers
# can stream-process documents instead of materializing the whole corpus.

def download_tinystories(cfg: BuildConfig) -> Iterator[Document]:
    if not HAS_HF_DATASETS:
        _warn_missing("datasets", "TinyStories download")
        return
    log.info("Downloading TinyStories (roneneldan/TinyStories) ...")
    ds = load_dataset("roneneldan/TinyStories", split="train", cache_dir=cfg.cache_dir)
    for i, row in enumerate(ds):
        if cfg.max_docs_per_source and i >= cfg.max_docs_per_source:
            break
        yield Document(text=row["text"], source="tinystories", doc_id=f"tinystories-{i}")


def _download_wikitext(cfg: BuildConfig, config_name: str, source_tag: str) -> Iterator[Document]:
    if not HAS_HF_DATASETS:
        _warn_missing("datasets", f"{source_tag} download")
        return
    log.info(f"Downloading WikiText ({config_name}) ...")
    ds = load_dataset("wikitext", config_name, split="train", cache_dir=cfg.cache_dir)
    # WikiText ships as line-by-line rows; articles are separated by headers
    # like " = Title = \n". We regroup lines into per-article documents so
    # downstream length/quality filters operate on coherent chunks.
    buffer: List[str] = []
    doc_idx = 0
    heading_re = re.compile(r"^\s*=\s[^=].*[^=]\s=\s*$")
    for row in ds:
        line = row["text"]
        if heading_re.match(line) and buffer:
            text = "".join(buffer).strip()
            if text:
                yield Document(text=text, source=source_tag, doc_id=f"{source_tag}-{doc_idx}")
                doc_idx += 1
                if cfg.max_docs_per_source and doc_idx >= cfg.max_docs_per_source:
                    return
            buffer = []
        buffer.append(line)
    if buffer:
        text = "".join(buffer).strip()
        if text:
            yield Document(text=text, source=source_tag, doc_id=f"{source_tag}-{doc_idx}")


def download_wikitext2(cfg: BuildConfig) -> Iterator[Document]:
    yield from _download_wikitext(cfg, "wikitext-2-raw-v1", "wikitext2")


def download_wikitext103(cfg: BuildConfig) -> Iterator[Document]:
    yield from _download_wikitext(cfg, "wikitext-103-raw-v1", "wikitext103")


def _fetch_gutenberg_book(book_id: int, cache_dir: Path) -> Optional[str]:
    """Fetch one Project Gutenberg book as plain UTF-8 text, with local caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"gutenberg_{book_id}.txt"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="ignore")

    if not HAS_REQUESTS:
        _warn_missing("requests", "Project Gutenberg download")
        return None

    candidate_urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    for url in candidate_urls:
        try:
            resp = requests.get(url, timeout=20)
            if resp.status_code == 200 and len(resp.text) > 1000:
                resp.encoding = resp.apparent_encoding or "utf-8"
                text = resp.text
                cache_path.write_text(text, encoding="utf-8")
                return text
        except requests.RequestException as exc:
            log.debug(f"Gutenberg fetch failed for {url}: {exc}")
    log.warning(f"Could not fetch Gutenberg book id={book_id} from any mirror URL.")
    return None


_GUTENBERG_START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
_GUTENBERG_END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*", re.IGNORECASE | re.DOTALL)


def _strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the standard Gutenberg license header/footer, keeping only the book body."""
    start_match = _GUTENBERG_START_RE.search(text)
    if start_match:
        text = text[start_match.end():]
    end_match = _GUTENBERG_END_RE.search(text)
    if end_match:
        text = text[: end_match.start()]
    return text.strip()


def download_gutenberg(cfg: BuildConfig, source_tag: str = "gutenberg") -> Iterator[Document]:
    cache_dir = Path(cfg.cache_dir) / "gutenberg"
    ids = cfg.gutenberg_ids
    if cfg.max_docs_per_source:
        ids = ids[: cfg.max_docs_per_source]
    log.info(f"Downloading {len(ids)} Project Gutenberg book(s) ...")
    for book_id in tqdm(ids, desc="gutenberg"):
        raw = _fetch_gutenberg_book(book_id, cache_dir)
        if not raw:
            continue
        body = _strip_gutenberg_boilerplate(raw)
        if body:
            yield Document(text=body, source=source_tag, doc_id=f"{source_tag}-{book_id}")


def download_public_domain(cfg: BuildConfig) -> Iterator[Document]:
    # Alias: same mechanism as `gutenberg`, tagged separately so the two
    # sources can be enabled/analyzed independently if desired.
    yield from download_gutenberg(cfg, source_tag="public_domain")


def download_openwebtext(cfg: BuildConfig) -> Iterator[Document]:
    if not HAS_HF_DATASETS:
        _warn_missing("datasets", "OpenWebText download")
        return
    log.info("Downloading OpenWebText (Skylion007/openwebtext) -- this is large, streaming ...")
    ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
    for i, row in enumerate(ds):
        if cfg.max_docs_per_source and i >= cfg.max_docs_per_source:
            break
        yield Document(text=row["text"], source="openwebtext", doc_id=f"openwebtext-{i}")


def download_codeparrot(cfg: BuildConfig) -> Iterator[Document]:
    if not HAS_HF_DATASETS:
        _warn_missing("datasets", "CodeParrot download")
        return
    log.info("Downloading CodeParrot (codeparrot/codeparrot-clean-valid) ...")
    ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    for i, row in enumerate(ds):
        if cfg.max_docs_per_source and i >= cfg.max_docs_per_source:
            break
        yield Document(text=row["content"], source="codeparrot", doc_id=f"codeparrot-{i}")


def download_the_stack(cfg: BuildConfig) -> Iterator[Document]:
    if not HAS_HF_DATASETS:
        _warn_missing("datasets", "The Stack download")
        return
    log.info("Downloading The Stack (bigcode/the-stack, python subset) -- this is GATED, "
              "requires `huggingface-cli login` with accepted terms ...")
    try:
        ds = load_dataset("bigcode/the-stack", data_dir="data/python", split="train", streaming=True)
    except Exception as exc:  # noqa: BLE001 - surfacing any auth/gating error to the user
        log.warning(f"The Stack download failed (likely needs HF auth/terms acceptance): {exc}")
        return
    for i, row in enumerate(ds):
        if cfg.max_docs_per_source and i >= cfg.max_docs_per_source:
            break
        yield Document(text=row["content"], source="the_stack", doc_id=f"the_stack-{i}")


def download_python_docs(cfg: BuildConfig) -> Iterator[Document]:
    if not HAS_REQUESTS:
        _warn_missing("requests", "Python docs download")
        return
    import tarfile
    import io

    cache_dir = Path(cfg.cache_dir) / "python_docs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive_path = cache_dir / "python-docs-text.tar.bz2"
    extract_dir = cache_dir / "extracted"

    if not extract_dir.exists():
        url = "https://docs.python.org/3/archives/python-3.12-docs-text.tar.bz2"
        log.info(f"Downloading official Python docs (plain text) from {url} ...")
        try:
            resp = requests.get(url, timeout=60, stream=True)
            resp.raise_for_status()
            archive_path.write_bytes(resp.content)
            with tarfile.open(archive_path, "r:bz2") as tar:
                tar.extractall(extract_dir)
        except Exception as exc:  # noqa: BLE001
            log.warning(f"Python docs download failed: {exc}")
            return

    txt_files = sorted(extract_dir.rglob("*.txt"))
    if cfg.max_docs_per_source:
        txt_files = txt_files[: cfg.max_docs_per_source]
    log.info(f"Loaded {len(txt_files)} Python doc pages.")
    for i, path in enumerate(txt_files):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if text.strip():
            yield Document(text=text, source="python_docs", doc_id=f"python_docs-{i}")


def _list_man_pages_via_mandb() -> List[str]:
    """Preferred path: ask `man -k .` (requires an indexed `mandb`)."""
    try:
        listing = subprocess.run(
            ["man", "-k", "."], capture_output=True, text=True, timeout=30
        ).stdout
    except Exception as exc:  # noqa: BLE001
        log.debug(f"`man -k .` failed: {exc}")
        return []
    names = []
    for line in listing.splitlines():
        m = re.match(r"^(\S+)\s*\(\d+\w*\)", line)
        if m:
            names.append(m.group(1))
    return names


def _list_man_pages_via_filesystem() -> List[str]:
    """Fallback path: glob the standard man directories directly (works even without mandb)."""
    names: List[str] = []
    for man_root in (Path("/usr/share/man"), Path("/usr/local/share/man")):
        if not man_root.exists():
            continue
        for section_dir in man_root.glob("man*"):
            for page_path in section_dir.glob("*"):
                # Strip section suffix and .gz, e.g. "ls.1.gz" -> "ls"
                stem = page_path.name.split(".")[0]
                if stem:
                    names.append(stem)
    return names


def download_man_pages(cfg: BuildConfig) -> Iterator[Document]:
    """Read local Linux man pages via the system `man` command. No-op on systems without it."""
    if shutil.which("man") is None:
        log.warning("`man` binary not found on PATH -- skipping man_pages source "
                     "(this source only works on Linux/macOS with man-db installed).")
        return

    page_names = _list_man_pages_via_mandb()
    if not page_names:
        log.info("`man -k .` returned nothing (mandb likely not indexed) -- "
                  "falling back to scanning man directories on disk.")
        page_names = _list_man_pages_via_filesystem()

    page_names = sorted(set(page_names))
    if not page_names:
        log.warning("No man pages found on this system -- skipping man_pages source.")
        return
    if cfg.max_docs_per_source:
        page_names = page_names[: cfg.max_docs_per_source]

    log.info(f"Reading {len(page_names)} man page(s) ...")
    for i, name in enumerate(tqdm(page_names, desc="man_pages")):
        try:
            result = subprocess.run(
                f"man {name} 2>/dev/null | col -bx", shell=True,
                capture_output=True, text=True, timeout=10,
            )
            text = result.stdout
        except Exception:
            continue
        if text.strip():
            yield Document(text=text, source="man_pages", doc_id=f"man_pages-{name}")


SOURCE_DOWNLOADERS: Dict[str, Callable[[BuildConfig], Iterator[Document]]] = {
    "tinystories": download_tinystories,
    "wikitext2": download_wikitext2,
    "wikitext103": download_wikitext103,
    "gutenberg": download_gutenberg,
    "public_domain": download_public_domain,
    "openwebtext": download_openwebtext,
    "codeparrot": download_codeparrot,
    "the_stack": download_the_stack,
    "python_docs": download_python_docs,
    "man_pages": download_man_pages,
}


# =============================================================================
# SECTION 4: CLEANING
# =============================================================================

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_CONTROL_CHAR_RE = re.compile(
    "[" + "".join(chr(c) for c in range(0, 32) if c not in (9, 10, 13)) + "]"
)


def strip_html(text: str) -> str:
    """Remove HTML markup. Uses BeautifulSoup if available, else a regex fallback."""
    if "<" not in text or ">" not in text:
        return text
    if HAS_BS4:
        try:
            return BeautifulSoup(text, "html.parser").get_text(separator=" ")
        except Exception:  # noqa: BLE001 - fall back to regex on any parser error
            pass
    return _HTML_TAG_RE.sub(" ", text)


def normalize_unicode(text: str) -> str:
    """Fix mojibake (if `ftfy` is available) and normalize to NFKC form."""
    if HAS_FTFY:
        text = ftfy.fix_text(text)
    text = unicodedata.normalize("NFKC", text)
    return text


def remove_control_characters(text: str) -> str:
    return _CONTROL_CHAR_RE.sub("", text)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_document(doc: Document) -> Document:
    text = doc.text
    text = strip_html(text)
    text = normalize_unicode(text)
    text = remove_control_characters(text)
    text = normalize_whitespace(text)
    return Document(text=text, source=doc.source, doc_id=doc.doc_id)


# =============================================================================
# SECTION 5: LANGUAGE + QUALITY FILTERING
# =============================================================================

def detect_language(text: str) -> str:
    """Best-effort language code. Falls back to an ASCII-ratio heuristic."""
    if HAS_LANGDETECT:
        try:
            return _langdetect_detect(text[:2000])
        except Exception:  # noqa: BLE001 - langdetect raises on short/odd text
            pass
    # Heuristic fallback: treat as English if it's overwhelmingly ASCII letters.
    sample = text[:1000]
    if not sample:
        return "unknown"
    ascii_letters = sum(1 for c in sample if c.isascii() and c.isalpha())
    ratio = ascii_letters / max(1, len(sample))
    return "en" if ratio > 0.5 else "unknown"


def passes_language_filter(text: str, target_language: str) -> bool:
    return detect_language(text) == target_language


def passes_quality_filter(text: str, cfg: BuildConfig) -> bool:
    """
    Heuristic quality filter loosely inspired by the Gopher/C4 rulesets:
    reject documents that are too short/long, too symbol-heavy, too
    repetitive, or otherwise unlikely to be well-formed natural text or code.
    """
    n_chars = len(text)
    if n_chars < cfg.min_doc_chars or n_chars > cfg.max_doc_chars:
        return False

    words = text.split()
    n_words = len(words)
    if n_words < 10:
        return False

    mean_word_len = sum(len(w) for w in words) / n_words
    if not (2.0 <= mean_word_len <= 15.0):
        return False

    alpha_chars = sum(1 for c in text if c.isalpha())
    alpha_ratio = alpha_chars / n_chars
    if alpha_ratio < 0.5:
        return False

    unique_word_ratio = len(set(w.lower() for w in words)) / n_words
    if unique_word_ratio < 0.2:
        return False  # extremely repetitive text (e.g. boilerplate spam)

    lines = [l for l in text.split("\n") if l.strip()]
    if lines:
        # Reject documents dominated by a single repeated line.
        most_common_count = max(lines.count(l) for l in set(lines))
        if most_common_count / len(lines) > 0.3 and len(lines) > 5:
            return False

    return True


def filter_document(doc: Document, cfg: BuildConfig) -> bool:
    if cfg.quality_filter_enabled and not passes_quality_filter(doc.text, cfg):
        return False
    if cfg.language_filter_enabled and doc.source not in ("codeparrot", "the_stack", "man_pages", "python_docs"):
        if not passes_language_filter(doc.text, cfg.target_language):
            return False
    return True


# =============================================================================
# SECTION 6: DEDUPLICATION
# =============================================================================

def _normalize_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def exact_deduplicate(docs: List[Document]) -> List[Document]:
    seen: set = set()
    out: List[Document] = []
    for doc in docs:
        digest = hashlib.sha256(_normalize_for_hash(doc.text).encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            out.append(doc)
    log.info(f"Exact dedup: {len(docs)} -> {len(out)} documents "
              f"({len(docs) - len(out)} exact duplicates removed).")
    return out


def _shingles(text: str, k: int = 5) -> set:
    words = text.split()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def near_deduplicate(docs: List[Document], threshold: float = 0.85, band_size: int = 20) -> List[Document]:
    """
    Approximate near-duplicate removal using banded shingle signatures.
    This is a lightweight, dependency-free stand-in for full MinHash/LSH:
    documents are bucketed by a coarse signature (a sample of their
    5-word shingles); only documents that land in the same bucket are
    compared pairwise with Jaccard similarity, which keeps the whole
    operation roughly linear instead of O(n^2) over the full corpus.
    """
    buckets: Dict[str, List[int]] = {}
    shingle_cache: Dict[int, set] = {}

    for i, doc in enumerate(docs):
        shingles = _shingles(doc.text)
        shingle_cache[i] = shingles
        if not shingles:
            continue
        # Coarse signature: smallest `band_size` shingles by hash value (MinHash-ish).
        hashed = sorted(hashlib.md5(s.encode("utf-8")).hexdigest() for s in shingles)[:band_size]
        signature = "|".join(hashed[:3])  # bucket key from the 3 smallest hashes
        buckets.setdefault(signature, []).append(i)

    to_drop: set = set()
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for a_idx in range(len(indices)):
            i = indices[a_idx]
            if i in to_drop:
                continue
            for b_idx in range(a_idx + 1, len(indices)):
                j = indices[b_idx]
                if j in to_drop:
                    continue
                if _jaccard(shingle_cache[i], shingle_cache[j]) >= threshold:
                    to_drop.add(j)  # keep the first occurrence

    out = [doc for i, doc in enumerate(docs) if i not in to_drop]
    log.info(f"Near-dedup: {len(docs)} -> {len(out)} documents "
              f"({len(to_drop)} near-duplicates removed, threshold={threshold}).")
    return out


# =============================================================================
# SECTION 7: SPLITTING
# =============================================================================

def train_val_test_split(
    docs: List[Document], val_ratio: float, test_ratio: float, seed: int
) -> Tuple[List[Document], List[Document], List[Document]]:
    rng = random.Random(seed)
    shuffled = docs[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train = n - n_val - n_test

    train_docs = shuffled[:n_train]
    val_docs = shuffled[n_train:n_train + n_val]
    test_docs = shuffled[n_train + n_val:]
    return train_docs, val_docs, test_docs


# =============================================================================
# SECTION 8: TOKENIZERS
# =============================================================================

class CharTokenizer:
    """Simple character-level tokenizer: one token id per unique character."""

    def __init__(self) -> None:
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}

    def build_vocab(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> List[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[i] for i in ids if i in self.itos)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"stoi": self.stoi}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        tok = cls()
        tok.stoi = data["stoi"]
        tok.itos = {int(v): k for k, v in tok.stoi.items()}
        return tok


class BPETokenizer:
    """Thin wrapper around HuggingFace `tokenizers`' byte-level BPE."""

    def __init__(self) -> None:
        if not HAS_HF_TOKENIZERS:
            raise RuntimeError(
                "The `tokenizers` package is required for BPE tokenization. "
                "Install it with: pip install tokenizers"
            )
        self._tok: Optional[ByteLevelBPETokenizer] = None

    def train(self, files: List[str], vocab_size: int, min_frequency: int = 2) -> None:
        tok = ByteLevelBPETokenizer()
        tok.train(
            files=files,
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        )
        self._tok = tok

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str) -> List[int]:
        return self._tok.encode(text).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._tok.save_model(str(directory))

    @classmethod
    def load(cls, directory: Path) -> "BPETokenizer":
        inst = cls.__new__(cls)
        inst._tok = ByteLevelBPETokenizer(
            str(directory / "vocab.json"), str(directory / "merges.txt")
        )
        return inst


# =============================================================================
# SECTION 9: STATISTICS
# =============================================================================

def compute_corpus_stats(docs: List[Document]) -> Dict:
    total_chars = sum(len(d.text) for d in docs)
    total_words = sum(len(d.text.split()) for d in docs)
    by_source: Dict[str, int] = {}
    for d in docs:
        by_source[d.source] = by_source.get(d.source, 0) + 1

    doc_lengths = [len(d.text) for d in docs] or [0]
    return {
        "num_documents": len(docs),
        "total_characters": total_chars,
        "total_words": total_words,
        "documents_per_source": by_source,
        "avg_doc_length_chars": round(statistics.mean(doc_lengths), 2),
        "median_doc_length_chars": statistics.median(doc_lengths),
        "min_doc_length_chars": min(doc_lengths),
        "max_doc_length_chars": max(doc_lengths),
    }


def compute_sequence_length_stats(lengths: List[int]) -> Dict:
    if not lengths:
        return {}
    sorted_lens = sorted(lengths)

    def pct(p: float) -> float:
        idx = min(len(sorted_lens) - 1, int(len(sorted_lens) * p))
        return sorted_lens[idx]

    return {
        "count": len(lengths),
        "mean": round(statistics.mean(lengths), 2),
        "median": statistics.median(lengths),
        "stdev": round(statistics.stdev(lengths), 2) if len(lengths) > 1 else 0.0,
        "min": min(lengths),
        "max": max(lengths),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
    }


def compute_vocab_stats(vocab_size: int, token_counts: List[int]) -> Dict:
    total_tokens = sum(token_counts)
    return {
        "vocab_size": vocab_size,
        "total_tokens": total_tokens,
        "avg_tokens_per_doc": round(total_tokens / len(token_counts), 2) if token_counts else 0,
    }


# =============================================================================
# SECTION 10: PIPELINE ORCHESTRATOR
# =============================================================================

class DatasetBuilder:
    """Runs the full download -> clean -> filter -> dedup -> split -> tokenize pipeline."""

    def __init__(self, cfg: BuildConfig) -> None:
        self.cfg = cfg
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # -- stage 1: download + clean + filter -----------------------------------
    def _collect_documents(self) -> List[Document]:
        all_docs: List[Document] = []
        for source in self.cfg.sources:
            if source not in SOURCE_DOWNLOADERS:
                log.warning(f"Unknown source '{source}' -- skipping. "
                            f"Valid sources: {', '.join(ALL_SOURCES)}")
                continue
            if source in OPTIONAL_SOURCES:
                log.info(f"Source '{source}' is OPTIONAL and may be large/gated.")

            downloader = SOURCE_DOWNLOADERS[source]
            n_kept, n_seen = 0, 0
            for raw_doc in downloader(self.cfg):
                n_seen += 1
                doc = clean_document(raw_doc)
                if not doc.text:
                    continue
                if filter_document(doc, self.cfg):
                    all_docs.append(doc)
                    n_kept += 1
            log.info(f"[{source}] kept {n_kept}/{n_seen} documents after cleaning + filtering.")
        return all_docs

    # -- stage 2: dedup ---------------------------------------------------------
    def _deduplicate(self, docs: List[Document]) -> List[Document]:
        if self.cfg.dedup_enabled:
            docs = exact_deduplicate(docs)
        if self.cfg.near_dedup_enabled:
            docs = near_deduplicate(docs)
        return docs

    # -- stage 3: tokenizer training ---------------------------------------------
    def _train_tokenizers(self, train_docs: List[Document]) -> Dict[str, object]:
        train_text = "\n\n".join(d.text for d in train_docs)
        tokenizers_out: Dict[str, object] = {}

        if self.cfg.tokenizer_type in ("char", "both"):
            char_tok = CharTokenizer()
            char_tok.build_vocab(train_text)
            tokenizers_out["char"] = char_tok
            log.info(f"CharTokenizer built: vocab_size={char_tok.vocab_size}")

        if self.cfg.tokenizer_type in ("bpe", "both"):
            if not HAS_HF_TOKENIZERS:
                _warn_missing("tokenizers", "BPE tokenizer training")
            else:
                tmp_path = self.output_dir / "_bpe_train_corpus.txt"
                tmp_path.write_text(train_text, encoding="utf-8")
                bpe_tok = BPETokenizer()
                bpe_tok.train([str(tmp_path)], vocab_size=self.cfg.bpe_vocab_size)
                tokenizers_out["bpe"] = bpe_tok
                tmp_path.unlink(missing_ok=True)
                log.info(f"BPETokenizer trained: vocab_size={bpe_tok.vocab_size}")

        return tokenizers_out

    # -- stage 4: save ------------------------------------------------------------
    @staticmethod
    def _write_split(docs: List[Document], path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(doc.text.strip())
                f.write("\n\n")

    def run(self) -> Dict:
        log.info(f"Starting dataset build. Sources: {self.cfg.sources}")
        docs = self._collect_documents()
        if not docs:
            log.error("No documents were collected from any source. Aborting.")
            return {}

        docs = self._deduplicate(docs)
        train_docs, val_docs, test_docs = train_val_test_split(
            docs, self.cfg.val_ratio, self.cfg.test_ratio, self.cfg.seed
        )
        log.info(f"Split: train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}")

        train_path = self.output_dir / "train.txt"
        val_path = self.output_dir / "val.txt"
        self._write_split(train_docs, train_path)
        self._write_split(val_docs, val_path)
        if test_docs:
            self._write_split(test_docs, self.output_dir / "test.txt")
        log.info(f"Wrote {train_path} and {val_path}")

        tokenizers_out = self._train_tokenizers(train_docs)
        tok_dir = self.output_dir / "tokenizer"
        tok_dir.mkdir(exist_ok=True)

        seq_len_stats: Dict[str, Dict] = {}
        vocab_stats: Dict[str, Dict] = {}

        if "char" in tokenizers_out:
            char_tok: CharTokenizer = tokenizers_out["char"]
            char_tok.save(tok_dir / "char_tokenizer.json")
            token_counts = [len(char_tok.encode(d.text)) for d in train_docs]
            seq_len_stats["char"] = compute_sequence_length_stats(token_counts)
            vocab_stats["char"] = compute_vocab_stats(char_tok.vocab_size, token_counts)

        if "bpe" in tokenizers_out:
            bpe_tok: BPETokenizer = tokenizers_out["bpe"]
            bpe_tok.save(tok_dir / "bpe")
            sample = train_docs[: min(2000, len(train_docs))]
            token_counts = [len(bpe_tok.encode(d.text)) for d in sample]
            seq_len_stats["bpe"] = compute_sequence_length_stats(token_counts)
            vocab_stats["bpe"] = compute_vocab_stats(bpe_tok.vocab_size, token_counts)

        report = {
            "config": asdict(self.cfg),
            "corpus_stats": {
                "all": compute_corpus_stats(docs),
                "train": compute_corpus_stats(train_docs),
                "val": compute_corpus_stats(val_docs),
                "test": compute_corpus_stats(test_docs) if test_docs else {},
            },
            "vocab_stats": vocab_stats,
            "sequence_length_stats": seq_len_stats,
        }
        stats_path = self.output_dir / "stats.json"
        stats_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info(f"Wrote statistics report to {stats_path}")

        _print_report(report)
        return report


def _print_report(report: Dict) -> None:
    print("\n" + "=" * 70)
    print("DATASET BUILD REPORT")
    print("=" * 70)
    for split_name, stats in report["corpus_stats"].items():
        if not stats:
            continue
        print(f"\n[{split_name}]")
        print(f"  documents        : {stats['num_documents']}")
        print(f"  total characters : {stats['total_characters']:,}")
        print(f"  total words      : {stats['total_words']:,}")
        print(f"  avg doc length   : {stats['avg_doc_length_chars']} chars")
        print(f"  by source        : {stats['documents_per_source']}")

    for tok_name, stats in report["vocab_stats"].items():
        print(f"\n[tokenizer: {tok_name}]")
        print(f"  vocab_size          : {stats['vocab_size']}")
        print(f"  total_tokens (train): {stats['total_tokens']:,}")
        print(f"  avg_tokens_per_doc  : {stats['avg_tokens_per_doc']}")
        seq = report["sequence_length_stats"].get(tok_name, {})
        if seq:
            print(f"  seq length p50/p90/p95/p99: "
                  f"{seq['p50']}/{seq['p90']}/{seq['p95']}/{seq['p99']}")
    print("=" * 70 + "\n")


# =============================================================================
# SECTION 11: `stats` SUBCOMMAND -- analyze already-built train.txt/val.txt
# =============================================================================

def analyze_existing_split(data_dir: Path) -> Dict:
    result: Dict = {}
    for name in ("train.txt", "val.txt", "test.txt"):
        path = data_dir / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs = [Document(text=t, source="unknown") for t in text.split("\n\n") if t.strip()]
        result[name] = compute_corpus_stats(docs)

    tok_dir = data_dir / "tokenizer"
    char_path = tok_dir / "char_tokenizer.json"
    if char_path.exists():
        tok = CharTokenizer.load(char_path)
        result["char_tokenizer"] = {"vocab_size": tok.vocab_size}

    bpe_dir = tok_dir / "bpe"
    if HAS_HF_TOKENIZERS and (bpe_dir / "vocab.json").exists():
        tok = BPETokenizer.load(bpe_dir)
        result["bpe_tokenizer"] = {"vocab_size": tok.vocab_size}

    return result


# =============================================================================
# SECTION 12: CLI
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build clean, tokenized train.txt/val.txt datasets for MiniGPT."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_p = subparsers.add_parser("build", help="Run the full dataset build pipeline.")
    build_p.add_argument("--sources", nargs="+", default=["tinystories", "wikitext2"],
                          choices=list(ALL_SOURCES),
                          help=f"Which sources to include. Options: {', '.join(ALL_SOURCES)}")
    build_p.add_argument("--max-docs-per-source", type=int, default=None,
                          help="Cap on documents pulled per source (useful for quick tests).")
    build_p.add_argument("--gutenberg-ids", type=int, nargs="+", default=None,
                          help="Custom list of Project Gutenberg book IDs.")
    build_p.add_argument("--min-doc-chars", type=int, default=200)
    build_p.add_argument("--max-doc-chars", type=int, default=200_000)
    build_p.add_argument("--target-language", type=str, default="en")
    build_p.add_argument("--no-language-filter", action="store_true")
    build_p.add_argument("--no-quality-filter", action="store_true")
    build_p.add_argument("--no-dedup", action="store_true")
    build_p.add_argument("--no-near-dedup", action="store_true")
    build_p.add_argument("--val-ratio", type=float, default=0.05)
    build_p.add_argument("--test-ratio", type=float, default=0.0)
    build_p.add_argument("--seed", type=int, default=1337)
    build_p.add_argument("--tokenizer", type=str, default="char", choices=["char", "bpe", "both"])
    build_p.add_argument("--vocab-size", type=int, default=8000, help="BPE vocab size (ignored for char tokenizer).")
    build_p.add_argument("--output-dir", type=str, default="./data")
    build_p.add_argument("--cache-dir", type=str, default="./data/_raw_cache")

    stats_p = subparsers.add_parser("stats", help="Print statistics for an existing train.txt/val.txt build.")
    stats_p.add_argument("--data-dir", type=str, default="./data")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "build":
        cfg = BuildConfig(
            sources=args.sources,
            max_docs_per_source=args.max_docs_per_source,
            gutenberg_ids=args.gutenberg_ids or list(DEFAULT_GUTENBERG_IDS),
            min_doc_chars=args.min_doc_chars,
            max_doc_chars=args.max_doc_chars,
            target_language=args.target_language,
            language_filter_enabled=not args.no_language_filter,
            quality_filter_enabled=not args.no_quality_filter,
            dedup_enabled=not args.no_dedup,
            near_dedup_enabled=not args.no_near_dedup,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            tokenizer_type=args.tokenizer,
            bpe_vocab_size=args.vocab_size,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
        )
        builder = DatasetBuilder(cfg)
        builder.run()

    elif args.command == "stats":
        result = analyze_existing_split(Path(args.data_dir))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
