from fractions import Fraction
from math import fsum, sqrt
from pathlib import Path
import struct
from base64 import b64decode
import subprocess
import sys
import unittest

from kbeval import dense
from kbeval.__main__ import (
    CHUNKINGS, DATA, DENSE_METHODS, EMBEDDINGS, RERANK_SCORES, _chunks_for_scoring, build_dense_report,
    load_data, load_held_out_questions, load_synonyms, make_chunks, pairs_to_score,
)
from kbeval.chunk import Chunk


ROOT = Path(__file__).resolve().parents[1]


def chunk(name: str, text: str = "") -> Chunk:
    return Chunk(name, (), 0, len(text), text)


def store(vectors: dict[str, list[float]]) -> dense.VectorStore:
    return dense.VectorStore({dense.text_key(text): dense.pack(vector) for text, vector in vectors.items()}, 2)


class VectorStoreTests(unittest.TestCase):
    def test_pack_stores_unit_length_vectors(self):
        values = struct.unpack("<2e", b64decode(dense.pack([3.0, 4.0])))
        self.assertAlmostEqual(values[0], 0.6, places=3)
        self.assertAlmostEqual(values[1], 0.8, places=3)
        self.assertAlmostEqual(sqrt(fsum(value * value for value in values)), 1.0, places=3)

    def test_key_ignores_spacing_but_not_wording(self):
        self.assertEqual(dense.text_key("保修  两年。\n"), dense.text_key("保修 两年。"))
        self.assertNotEqual(dense.text_key("保修两年。"), dense.text_key("保修三年。"))

    def test_missing_text_is_reported_instead_of_guessed(self):
        with self.assertRaisesRegex(ValueError, "录好的向量里没有这段文字"):
            store({"有": [1.0, 0.0]}).get("没有")

    def test_cosine_by_hand(self):
        self.assertAlmostEqual(dense.cosine((1.0, 0.0), (0.6, 0.8)), 0.6)
        self.assertEqual(dense.cosine((0.0, 0.0), (1.0, 0.0)), 0.0)


class DenseIndexTests(unittest.TestCase):
    def test_ranks_by_angle_not_by_shared_words(self):
        near, far = chunk("near.md", "签收后请保留外箱。"), chunk("far.md", "纸箱回收须知。")
        vectors = store({
            near.text: [0.9, 0.1],
            far.text: [0.1, 0.9],
            dense.QUERY_PREFIX + "纸箱要留吗": [1.0, 0.0],
        })
        ranked = dense.DenseIndex([far, near], vectors).rank("纸箱要留吗")
        self.assertEqual([item.document for item, _ in ranked], ["near.md", "far.md"])
        self.assertGreater(ranked[0][1], ranked[1][1])


class FusionTests(unittest.TestCase):
    def test_reciprocal_rank_fusion_by_hand(self):
        a, b, c = chunk("a.md"), chunk("b.md"), chunk("c.md")
        merged = dense.reciprocal_rank_fusion([[(a, 9), (b, 5), (c, 1)], [(b, 0.9), (c, 0.5), (a, 0.1)]])
        self.assertEqual([item.document for item, _ in merged], ["b.md", "a.md", "c.md"])
        self.assertEqual(
            [score for _, score in merged],
            [Fraction(1, 62) + Fraction(1, 61), Fraction(1, 61) + Fraction(1, 63), Fraction(1, 63) + Fraction(1, 62)],
        )

    def test_fusion_uses_positions_not_raw_scores(self):
        a, b = chunk("a.md"), chunk("b.md")
        merged = dense.reciprocal_rank_fusion([[(a, 1000), (b, 1)], [(b, 0.51), (a, 0.5)]])
        # One first place and one second place each: a tie, broken by document name.
        self.assertEqual(merged[0][1], merged[1][1])
        self.assertEqual(merged[0][0].document, "a.md")


class RerankTests(unittest.TestCase):
    def test_pieces_split_sentences_and_heading_lines(self):
        self.assertEqual(
            dense.pieces("## 签收\n请保留外箱。退换时要用！\n\n请保留外箱。"),
            ["签收", "请保留外箱。", "退换时要用！"],
        )

    def test_reorders_only_the_head_by_best_sentence(self):
        first = chunk("first.md", "配送范围说明。运费另计。")
        second = chunk("second.md", "包装说明。签收后请保留外箱。")
        tail = chunk("tail.md", "签收后请保留外箱。")
        vectors = store({
            "纸箱要留吗": [1.0, 0.0],
            "配送范围说明。": [0.2, 0.8],
            "运费另计。": [0.1, 0.9],
            "包装说明。": [0.5, 0.5],
            "签收后请保留外箱。": [1.0, 0.0],
        })
        ranked = [(first, 3), (second, 2), (tail, 1)]
        reranked = dense.rerank_by_sentence("纸箱要留吗", ranked, vectors, top_n=2)
        self.assertEqual([item.document for item, _ in reranked], ["second.md", "first.md", "tail.md"])
        self.assertEqual(reranked[2], ranked[2])
        self.assertAlmostEqual(reranked[0][1], 1.0, places=3)


class RerankModelTests(unittest.TestCase):
    def test_pair_key_depends_on_question_and_passage(self):
        self.assertEqual(dense.pair_key("纸箱要留吗", "请保留  外箱。"), dense.pair_key("纸箱要留吗", "请保留 外箱。"))
        self.assertNotEqual(dense.pair_key("纸箱要留吗", "请保留外箱。"), dense.pair_key("泡沫要留吗", "请保留外箱。"))
        self.assertNotEqual(dense.pair_key("纸箱要留吗", "请保留外箱。"), dense.pair_key("纸箱要留吗", "运费另计。"))

    def test_reorders_only_the_head_by_recorded_pair_scores(self):
        first, second, tail = chunk("first.md", "运费另计。"), chunk("second.md", "请保留外箱。"), chunk("tail.md", "外箱说明。")
        scores = dense.ScoreStore({
            dense.pair_key("纸箱要留吗", first.text): -3.5,
            dense.pair_key("纸箱要留吗", second.text): 4.25,
        })
        ranked = [(first, 3), (second, 2), (tail, 1)]
        reranked = dense.rerank_by_model("纸箱要留吗", ranked, scores, top_n=2)
        self.assertEqual([(item.document, score) for item, score in reranked[:2]], [("second.md", 4.25), ("first.md", -3.5)])
        self.assertEqual(reranked[2], ranked[2])

    def test_missing_pair_is_reported_instead_of_guessed(self):
        with self.assertRaisesRegex(ValueError, "录好的重排分数里没有这一对"):
            dense.ScoreStore({}).get("纸箱要留吗", "请保留外箱。")


class RecordedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents, cls.questions = load_data()
        cls.held_out = load_held_out_questions(cls.documents, cls.questions, DATA / "held_out.jsonl")
        cls.store = dense.VectorStore.load(EMBEDDINGS)
        cls.scores = dense.ScoreStore.load(RERANK_SCORES)
        cls.report = build_dense_report(
            cls.documents, cls.questions, cls.held_out, cls.store, load_synonyms(), cls.scores,
        )

    def test_recording_covers_every_chunk_sentence_and_question(self):
        chunk_sets = [_chunks_for_scoring(self.documents, make_chunks(self.documents, name)) for name in CHUNKINGS]
        questions = [item["question"] for item in self.questions + self.held_out]
        needed = dense.texts_to_embed(chunk_sets, questions)
        self.assertEqual({dense.text_key(text) for text in needed}, set(self.store.encoded))
        self.assertEqual(self.store.dimensions, 512)

    def test_recorded_scores_cover_exactly_the_pairs_sent_to_the_rerank_model(self):
        questions = [item["question"] for item in self.questions + self.held_out]
        pairs = pairs_to_score(self.documents, questions, self.store)
        needed = {dense.pair_key(question, text) for question, texts in pairs.items() for text in texts}
        self.assertEqual(needed, set(self.scores.scores))

    def test_recorded_results(self):
        def column(dataset: str, field: str) -> dict[str, int]:
            methods = self.report["datasets"][dataset]["methods"]
            return {name: methods[name][field] for name in DENSE_METHODS}

        self.assertEqual(
            column("original", "top1"),
            {"bm25": 39, "bm25+expand": 40, "dense": 35, "hybrid": 39, "hybrid+rerank": 37,
             "hybrid+cross": 37},
        )
        self.assertEqual(
            column("held_out", "top1"),
            {"bm25": 3, "bm25+expand": 3, "dense": 7, "hybrid": 5, "hybrid+rerank": 7,
             "hybrid+cross": 8},
        )
        self.assertEqual(
            column("held_out", "recall_at_3"),
            {"bm25": 8, "bm25+expand": 8, "dense": 8, "hybrid": 8, "hybrid+rerank": 8,
             "hybrid+cross": 8},
        )
        self.assertEqual(
            column("original", "recall_at_3"),
            {"bm25": 39, "bm25+expand": 40, "dense": 39, "hybrid": 39, "hybrid+rerank": 39,
             "hybrid+cross": 39},
        )

    def test_held_out_question_fixed_by_vectors(self):
        ranks = {name: row["ranks"]["H02"] for name, row in self.report["datasets"]["held_out"]["methods"].items()}
        self.assertEqual(ranks, {"bm25": 3, "bm25+expand": 3, "dense": 1, "hybrid": 1, "hybrid+rerank": 1,
                                 "hybrid+cross": 1})

    def test_command_runs_from_the_recording(self):
        output = subprocess.run(
            [sys.executable, "-m", "kbeval", "dense", "--per-question"], cwd=ROOT,
            check=True, capture_output=True, encoding="utf-8",
        ).stdout
        self.assertIn("留出题（8 题）", output)
        self.assertIn("合并后逐句细排（hybrid+rerank）｜排第 1 的 7/8｜进前 3 的 8/8", output)
        self.assertIn("合并后用重排模型（hybrid+cross）｜排第 1 的 8/8｜进前 3 的 8/8", output)
        self.assertIn("H02｜第 3 名、第 3 名、第 1 名、第 1 名、第 1 名、第 1 名", output)


if __name__ == "__main__":
    unittest.main()
