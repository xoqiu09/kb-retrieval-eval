"""向量检索、混合检索和句子级细排。

向量事先用 bge-small-zh-v1.5 算好并录在 data/embeddings/ 里，
评测时只读这份录好的文件，不需要模型，也不联网。
"""

from base64 import b64decode, b64encode
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

from .chunk import Chunk
from .retrieve import Ranked, _rank


MODEL = "bge-small-zh-v1.5"
# The model's own instruction for matching a short question to a longer passage.
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
RRF_K = 60
RERANK_TOP_N = 10
RERANK_MODEL = "bge-reranker-v2-m3"
_PIECE_BREAK = re.compile(r"(?<=[。！？!?])|[\r\n]+")
_HAS_CONTENT = re.compile(r"[0-9A-Za-z㐀-䶿一-鿿]")
Vector = tuple[float, ...]


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def text_key(text: str) -> str:
    return sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def pieces(text: str) -> list[str]:
    """把一块资料拆成句子和标题行，供细排逐句比较。"""
    found = []
    for piece in _PIECE_BREAK.split(text):
        piece = normalize_text(piece).lstrip("# ")
        if _HAS_CONTENT.search(piece) and piece not in found:
            found.append(piece)
    return found


def cosine(left: Vector, right: Vector) -> float:
    norm = sqrt(fsum(a * a for a in left)) * sqrt(fsum(b * b for b in right))
    return fsum(a * b for a, b in zip(left, right, strict=True)) / norm if norm else 0.0


def pack(vector: list[float]) -> str:
    norm = sqrt(fsum(value * value for value in vector)) or 1.0
    return b64encode(struct.pack(f"<{len(vector)}e", *(value / norm for value in vector))).decode("ascii")


class VectorStore:
    def __init__(self, vectors: dict[str, str], dimensions: int):
        self.encoded = vectors
        self.dimensions = dimensions
        self.decoded: dict[str, Vector] = {}

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("model") != MODEL or record.get("encoding") != "float16-le-base64":
            raise ValueError(f"向量文件的模型或编码不对：{path.name}")
        return cls(record["vectors"], record["dimensions"])

    def get(self, text: str) -> Vector:
        key = text_key(text)
        if key not in self.decoded:
            if key not in self.encoded:
                raise ValueError(f"录好的向量里没有这段文字，请先运行 embed 重新生成：{normalize_text(text)[:20]}")
            raw = b64decode(self.encoded[key])
            if len(raw) != 2 * self.dimensions:
                raise ValueError("向量长度与文件记录的维数不符")
            self.decoded[key] = struct.unpack(f"<{self.dimensions}e", raw)
        return self.decoded[key]


class DenseIndex:
    """向量检索：问题和每块资料各是一串数，按夹角余弦从近到远排。"""

    def __init__(self, chunks: list[Chunk], store: VectorStore):
        self.chunks = chunks
        self.store = store
        self.vectors = [store.get(chunk.text) for chunk in chunks]

    def rank(self, question: str) -> Ranked:
        query = self.store.get(QUERY_PREFIX + question)
        return _rank([(chunk, cosine(query, vector)) for chunk, vector in zip(self.chunks, self.vectors)])


def reciprocal_rank_fusion(rankings: list[Ranked], k: int = RRF_K) -> Ranked:
    """混合检索：每份名单里第 r 名得 1/(k+r) 分，把各名单的得分加起来再排。"""
    scores: dict[str, Fraction] = {}
    chunks: dict[str, Chunk] = {}
    for ranked in rankings:
        for position, (chunk, _) in enumerate(ranked, 1):
            chunks[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, Fraction(0)) + Fraction(1, k + position)
    return _rank([(chunks[chunk_id], score) for chunk_id, score in scores.items()])


def rerank_by_sentence(question: str, ranked: Ranked, store: VectorStore, top_n: int = RERANK_TOP_N) -> Ranked:
    """细排：只看粗找出来的前 top_n 块，按块里最像问题的那一句重新排；其余名次不动。"""
    query = store.get(question)
    head = [
        (chunk, max((cosine(query, store.get(piece)) for piece in pieces(chunk.text)), default=0.0))
        for chunk, _ in ranked[:top_n]
    ]
    return _rank(head) + ranked[top_n:]


def pair_key(question: str, text: str) -> str:
    return sha256(f"{normalize_text(question)}\n{normalize_text(text)}".encode("utf-8")).hexdigest()[:16]


class ScoreStore:
    """重排模型给“问题加一块资料”打的相关分，事先录好。"""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    @classmethod
    def load(cls, path: Path) -> "ScoreStore":
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("model") != RERANK_MODEL:
            raise ValueError(f"重排分数文件的模型不对：{path.name}")
        return cls(record["scores"])

    def get(self, question: str, text: str) -> float:
        key = pair_key(question, text)
        if key not in self.scores:
            raise ValueError(f"录好的重排分数里没有这一对，请先运行 score 重新生成：{normalize_text(question)[:20]}")
        return self.scores[key]


def rerank_by_model(question: str, ranked: Ranked, scores: ScoreStore, top_n: int = RERANK_TOP_N) -> Ranked:
    """重排：把问题和粗找出来的前 top_n 块逐对交给重排模型读，按它打的分重新排；其余名次不动。"""
    head = [(chunk, scores.get(question, chunk.text)) for chunk, _ in ranked[:top_n]]
    return _rank(head) + ranked[top_n:]


def score_pairs(pairs: dict[str, list[str]], url: str) -> dict:
    """向本机的重排模型服务要分数。只在重新录制时用，评测不走这里。"""
    scores = {}
    for question in sorted(pairs):
        documents = sorted({normalize_text(text) for text in pairs[question]})
        request = Request(
            f"{url.rstrip('/')}/v1/rerank",
            data=json.dumps({"model": RERANK_MODEL, "query": question, "documents": documents}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=300) as response:
            results = json.load(response)["results"]
        if sorted(row["index"] for row in results) != list(range(len(documents))):
            raise ValueError("重排服务返回的条数不对")
        for row in results:
            scores[pair_key(question, documents[row["index"]])] = round(row["relevance_score"], 6)
    return {"model": RERANK_MODEL, "scores": scores}


def texts_to_embed(chunk_sets: list[list[Chunk]], questions: list[str]) -> list[str]:
    texts = []
    for chunks in chunk_sets:
        for chunk in chunks:
            texts.append(chunk.text)
            texts.extend(pieces(chunk.text))
    for question in questions:
        texts.append(QUERY_PREFIX + question)
        texts.append(question)
    unique = {text_key(text): normalize_text(text) for text in texts}
    return [unique[key] for key in sorted(unique)]


def embed(texts: list[str], url: str, *, batch: int = 16) -> dict:
    """向本机的向量模型服务要向量。只在重新录制时用，评测不走这里。"""
    vectors = {}
    dimensions = 0
    for start in range(0, len(texts), batch):
        group = texts[start:start + batch]
        request = Request(
            f"{url.rstrip('/')}/v1/embeddings",
            data=json.dumps({"model": MODEL, "input": group}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=120) as response:
            rows = sorted(json.load(response)["data"], key=lambda row: row["index"])
        if len(rows) != len(group):
            raise ValueError("向量服务返回的条数不对")
        for text, row in zip(group, rows):
            dimensions = len(row["embedding"])
            vectors[text_key(text)] = pack(row["embedding"])
    return {"model": MODEL, "dimensions": dimensions, "encoding": "float16-le-base64", "vectors": vectors}
