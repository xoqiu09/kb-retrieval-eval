import argparse
from collections.abc import Iterable, Iterator
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import os
from pathlib import Path
import re
from stat import S_IMODE, S_ISREG
from uuid import uuid4

from .chunk import SENTENCE, Chunk, by_heading, fixed_width, gold_chunks
from .diagnose import explain_miss
from .metrics import reciprocal_rank, summarize
from .retrieve import BM25, DEFAULT_EXPANSION_WEIGHT, BigramOverlap, ExpansionWeight, Ranked, expand_query
from . import dense


DATA = Path(__file__).resolve().parents[1] / "data"
CHUNKINGS = {"heading": None, "fixed-200-0": 0, "fixed-200-50": 50}
RETRIEVERS = {"bm25": BM25, "bigram": BigramOverlap}
CUTOFFS = (1, 3, 5)
CONFIGS = {
    f"{chunking}/{retriever}/{k}": (chunking, retriever, k)
    for chunking in CHUNKINGS
    for retriever in RETRIEVERS
    for k in CUTOFFS
}
EXPANDED_SUFFIX = "/expanded"
ALL_CONFIGS = CONFIGS | {f"{name}{EXPANDED_SUFFIX}": config for name, config in CONFIGS.items()}
EMBEDDINGS = DATA / "embeddings" / f"{dense.MODEL}.json"
RERANK_SCORES = DATA / "rerank" / f"{dense.RERANK_MODEL}.json"
DENSE_CHUNKING = "fixed-200-50"
DENSE_METHODS = {
    "bm25": "关键词",
    "bm25+expand": "关键词加同义词表",
    "dense": "向量",
    "hybrid": "关键词和向量合并",
    "hybrid+rerank": "合并后逐句细排",
    "hybrid+cross": "合并后用重排模型",
}
_EXPORT_LOCATION = re.compile(
    r"https?://[^\s<>`\"'()、，。！？；]+"
    r"|(?P<local_path>"
    r"(?:(?<![\w./\\~-])(?:-[A-Za-z])?/+"
    r"|(?<![A-Za-z0-9_./\\~-])(?:-[A-Za-z])?(?:~[/\\]|[A-Za-z]:[/\\]|\\\\|/+(?=[\w.-]+/)))"
    r"[^\s/\\])",
    re.IGNORECASE,
)
_EXPORT_PRIVATE_TEXT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"
    r"|(?<![0-9])1[3-9][0-9](?:[0-9]{8}|-[0-9]{4}-[0-9]{4})(?![0-9])"
    r"|-----BEGIN .*PRIVATE KEY-----"
)
_FENCE_LINE = r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>[^\r\n]*)"
_COMMENT_OR_CODE = re.compile(
    r"\\[\\<`]|<!--|" + _FENCE_LINE + r"|^(?P<indented> {4}| {0,3}\t)"
    r"|(?<!`)(?P<ticks>`+)(?!`)"
    # A code span may cross a soft line break within the same block.
    r"(?:[^\r\n]|\r?\n(?![ \t]*\r?$| {0,3}(?:#{1,6}(?=[ \t]|\r?$)"
    r"|`{3,}|~{3,}|<!--|(?:[-+*]|1[.)])[ \t])))*?"
    r"(?<!`)(?P=ticks)(?!`)",
    re.MULTILINE,
)
_SENTENCE_BLOCK_BREAK = re.compile(
    r"(?P<blank>\r?\n[ \t]*\r?\n)"
    r"|(?P<heading>^ {0,3}#{1,6}(?=[ \t]|\r?$)[^\r\n]*)"
    + "|" + _FENCE_LINE
    + r"|^(?P<indent> {0,3})(?:[-+*]|(?P<number>[0-9]{1,9})(?P<delimiter>[.)]))[ \t]+",
    re.MULTILINE,
)


def _mask_html_comments(text: str, *, preserve_line_breaks: bool = False) -> str:
    if "<!--" not in text:
        return text
    parts = []
    end = position = 0
    fence = None
    code_end = -1
    while marker := _COMMENT_OR_CODE.search(text, position):
        position = marker.end()
        fence_marker, info = marker.group("fence", "info")
        if fence_marker:
            if fence is not None:
                if fence_marker.startswith(fence) and not info.strip(" \t"):
                    fence = None
                    code_end = position
            elif fence_marker[0] == "~" or "`" not in info:
                fence = fence_marker
        elif fence is not None:
            continue
        elif marker["indented"]:
            previous_end = max(0, marker.start() - 1)
            previous_start = text.rfind("\n", 0, previous_end) + 1
            previous_block = _SENTENCE_BLOCK_BREAK.match(text, previous_start)
            # An indented code block cannot interrupt a paragraph.
            if (code_end >= previous_start or not text[previous_start:previous_end].strip()
                    or (previous_block and previous_block["heading"])):
                newline = text.find("\n", position)
                code_end = position = len(text) if newline == -1 else newline
        elif marker[0] == "<!--":
            closing = text.find("-->", position)
            parts.append(text[end:marker.start()])
            end = len(text) if closing == -1 else closing + len("-->")
            # Keep character offsets aligned with the unmodified source.
            if preserve_line_breaks:
                parts.append(re.sub(r"[^\r\n]", " ", text[marker.start():end]))
            else:
                parts.append(" " * (end - marker.start()))
            position = end
        elif marker["ticks"] and "\n" in marker[0]:
            start_of_line = text.rfind("\n", 0, marker.start()) + 1
            block = _SENTENCE_BLOCK_BREAK.match(text, start_of_line)
            if block and block["heading"]:
                position = marker.end("ticks")
    parts.append(text[end:])
    return "".join(parts)


def _sentence_blocks(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    fence = None
    ordered_list = None
    for marker in _SENTENCE_BLOCK_BREAK.finditer(text):
        fence_marker = marker["fence"]
        if fence_marker:
            info = marker["info"]
            if fence is not None:
                if not fence_marker.startswith(fence) or info.strip(" \t"):
                    continue
                fence = None
            elif fence_marker[0] == "~" or "`" not in info:
                fence = fence_marker
            else:
                continue
        elif fence is not None and not marker["blank"]:
            continue

        number = marker["number"]
        list_kind = (marker["indent"], marker["delimiter"]) if number else None
        # A new ordered list can interrupt a paragraph only if it starts at 1.
        if (number and int(number) != 1 and list_kind != ordered_list
                and text[start:marker.start()].strip()):
            continue
        ordered_list = list_kind

        yield start, marker.start()
        if marker["heading"]:
            yield marker.span("heading")
        start = marker.end()
    yield start, len(text)


def _sentence_spans(documents: dict[str, str]) -> dict[str, dict[str, list[tuple[int, int]]]]:
    spans = {}
    for document, text in documents.items():
        visible = _mask_html_comments(text)
        for start, end in _sentence_blocks(visible):
            for match in SENTENCE.finditer(visible, start, end):
                sentence = match[0].strip()
                span = (match.end() - len(sentence), match.end())
                if text[span[0]:span[1]] == sentence:
                    spans.setdefault(sentence, {}).setdefault(document, []).append(span)
    return spans


def load_data() -> tuple[dict[str, str], list[dict[str, str]]]:
    documents = {
        path.name: path.read_bytes().decode("utf-8")
        for path in sorted((DATA / "kb").glob("*.md"))
    }
    return documents, load_questions(documents, DATA / "questions.jsonl")


def read_question_records(path: Path) -> Iterator[dict]:
    for line in path.read_text(encoding="utf-8").splitlines():
        yield json.loads(line)


def load_questions(documents: dict[str, str], path: Path) -> list[dict[str, str]]:
    sentences = _sentence_spans(documents)
    questions = []
    seen = set()
    answers = {}
    for record in read_question_records(path):
        qid, question, gold = (record[key] for key in ("id", "question", "gold"))
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError(f"题号无效或重复：{qid}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"题目为空：{qid}")
        if not isinstance(gold, str) or gold not in sentences:
            raise ValueError(f"语料中找不到标准原句：{qid}")
        if len(sentences[gold]) > 1:
            candidates = ", ".join(sorted(sentences[gold]))
            raise ValueError(f"标准原句出现在多篇文档中：{qid}（{candidates}）。请改用能明确适用对象的标准原句")
        previous_id, previous_gold = answers.setdefault(question.strip(), (qid, gold))
        if gold != previous_gold:
            raise ValueError(f"问题相同但标准原句不同：{previous_id}、{qid}")
        seen.add(qid)
        questions.append({"id": qid, "question": question, "gold": gold})
    if not questions:
        raise ValueError("题库为空")
    return questions


def check_held_out_ids(questions: list[dict[str, str]], held_out: Iterable[dict]) -> None:
    original_ids = {item["id"] for item in questions}
    shared_ids = original_ids.intersection(
        item["id"] for item in held_out if isinstance(item, dict) and isinstance(item.get("id"), str)
    )
    if shared_ids:
        raise ValueError(f"留出题与原有题的题号重复：{', '.join(sorted(shared_ids))}")


def load_held_out_questions(
    documents: dict[str, str], questions: list[dict[str, str]], path: Path,
) -> list[dict[str, str]]:
    held_out = load_questions(documents, path)
    check_held_out_ids(questions, held_out)
    return held_out


def make_chunks(documents: dict[str, str], chunking: str) -> list[Chunk]:
    overlap = CHUNKINGS[chunking]
    chunks = []
    for document, text in documents.items():
        visible = _mask_html_comments(text, preserve_line_breaks=True)
        if overlap is None:
            pieces = by_heading(document, text, visible=visible)
        else:
            pieces = fixed_width(document, text, 200, overlap, visible=visible)
        chunks.extend(pieces)
    return chunks


def _chunks_for_scoring(documents: dict[str, str], chunks: list[Chunk]) -> list[Chunk]:
    # Mask the whole document so comments spanning chunk boundaries stay hidden.
    visible = {document: _mask_html_comments(text) for document, text in documents.items()}
    return [replace(chunk, text=visible[chunk.document][chunk.start:chunk.end]) for chunk in chunks]


def query_result(
    record: dict[str, str], ranked: Ranked, gold_ids: set[str], k: int, *,
    retriever: str = "bm25", expansion: str = "",
) -> dict:
    rank = next((index for index, (chunk, _) in enumerate(ranked, 1) if chunk.id in gold_ids), None)
    diagnosis = None
    if rank is None or rank > k:
        question = f"{record['question']} {expansion}" if expansion else record["question"]
        diagnosis = explain_miss(question, record["gold"], ranked, rank, k, retriever=retriever)
        if expansion and rank is not None and rank > k + 1 and "ahead" not in diagnosis:
            diagnosis["ahead"] = [chunk.id for chunk, _ in ranked[:rank - 1]]
        if isinstance(diagnosis.get("tied_score"), Fraction):
            diagnosis["tied_score"] = float(diagnosis["tied_score"])
    return {
        "rank": rank,
        "gold_chunks": sorted(gold_ids),
        "top": [
            {"chunk": chunk.id, "score": float(score) if isinstance(score, Fraction) else score}
            for chunk, score in ranked[:k]
        ],
        "diagnosis": diagnosis,
    }


def chunk_metadata(chunk: Chunk) -> dict:
    return {"document": chunk.document, "title_path": chunk.title_path, "start": chunk.start, "end": chunk.end}


def build_report(
    documents: dict[str, str], questions: list[dict[str, str]], *,
    include_text: bool, synonyms: dict[str, list[str]] | None = None,
    expansion_weight: ExpansionWeight = DEFAULT_EXPANSION_WEIGHT,
    held_out: list[dict[str, str]] | None = None,
) -> dict:
    configs = {}
    held_out_configs = {}
    datasets = [(questions, configs)]
    if held_out is not None:
        datasets.append((held_out, held_out_configs))

    sentences = _sentence_spans(documents)
    chunk_index = {}
    for chunking in CHUNKINGS:
        chunks = make_chunks(documents, chunking)
        chunk_index[chunking] = {chunk.id: chunk_metadata(chunk) for chunk in chunks}
        if include_text:
            for chunk in chunks:
                chunk_index[chunking][chunk.id]["text"] = chunk.text

        scoring_chunks = _chunks_for_scoring(documents, chunks)
        indexes = {name: index_type(scoring_chunks) for name, index_type in RETRIEVERS.items()}
        for records, dataset_configs in datasets:
            matches = {item["id"]: gold_chunks(chunks, sentences.get(item["gold"], {})) for item in records}
            modes = {"": dict.fromkeys(matches, "")}
            if synonyms is not None:
                modes[EXPANDED_SUFFIX] = {item["id"]: expand_query(item["question"], synonyms) for item in records}
            for suffix, expansions in modes.items():
                for retriever, index in indexes.items():
                    rankings = {
                        item["id"]: index.rank(
                            item["question"], expansion=expansions[item["id"]], expansion_weight=expansion_weight,
                        )
                        for item in records
                    }
                    for k in CUTOFFS:
                        results = {
                            item["id"]: query_result(
                                item, rankings[item["id"]], matches[item["id"]], k,
                                retriever=retriever,
                                expansion=expansions[item["id"]] if expansion_weight else "",
                            )
                            for item in records
                        }
                        ranks = {qid: result["rank"] for qid, result in results.items()}
                        dataset_configs[f"{chunking}/{retriever}/{k}{suffix}"] = {
                            "chunk_count": len(chunks), **summarize(ranks, k), "results": results,
                        }

    candidates = ((name, row) for name, row in configs.items() if ALL_CONFIGS[name][2] == 3)
    winner, row = max(
        candidates, key=lambda entry: (entry[1]["recall"], entry[1]["mrr"], -entry[1]["chunk_count"]),
    )
    reason = (
        "按 Recall@3 降序、MRR 降序、块数升序选择，三项相同则取矩阵中先出现的设置。"
        f"该设置的 Recall@3={row['recall']:.4f}，MRR={row['mrr']:.5f}，共 {row['chunk_count']} 块。"
        "结论仅适用于这组虚构数据。"
    )
    report = {
        "questions": questions,
        "chunks": chunk_index,
        "configs": configs,
    }
    if synonyms is not None:
        report["expansion_weight"] = expansion_weight
    if held_out is not None:
        report["held_out"] = {"questions": held_out, "configs": held_out_configs}
    report["recommendation"] = {"config": winner, "reason": reason}
    return report


def read_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def report_payload(report: dict) -> bytes:
    weight = report.get("expansion_weight")
    if isinstance(weight, Decimal):
        # Keep the weight a JSON number and preserve the supplied decimal value.
        fields = {key: value for key, value in report.items() if key != "expansion_weight"}
        body = json.dumps(fields, ensure_ascii=False, indent=2)
        text = f'{{\n  "expansion_weight": {weight},{body[1:]}'
    else:
        text = json.dumps(report, ensure_ascii=False, indent=2)
    return (text + "\n").encode("utf-8")


def write_report(output: Path, payload: bytes) -> None:
    kb = DATA / "kb"
    try:
        mode = output.stat().st_mode
    except FileNotFoundError:
        # Check the original path before resolving anything through "..".
        output.parent.stat()
        target = output.resolve()
        if target.match("*.md") and target.parent.is_dir() and target.parent.samefile(kb):
            raise ValueError(f"报告不能写入知识库 Markdown 路径：{output}")
        if output.is_symlink():
            output.write_bytes(payload)
            return
        mode = None
    else:
        if not S_ISREG(mode):
            output.write_bytes(payload)
            return
        output = output.resolve(strict=True)
        destination = output.stat()
        for source in (DATA / "questions.jsonl", DATA / "held_out.jsonl", kb / "synonyms.json", *kb.glob("*.md")):
            try:
                source_stat = source.stat()
            except FileNotFoundError:
                continue
            if os.path.samestat(destination, source_stat):
                raise ValueError(f"报告不能覆盖评测输入文件：{output}")
        # Opening without truncation checks write access to the existing file.
        os.close(os.open(output, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0)))

    temporary = output.with_name(f".kbeval-{uuid4().hex}.tmp")
    stream = temporary.open("xb")
    try:
        with stream:
            if mode is not None:
                temporary.chmod(S_IMODE(mode))
            stream.write(payload)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def load_synonyms() -> dict[str, list[str]]:
    synonyms = read_report(DATA / "kb" / "synonyms.json")
    if not isinstance(synonyms, dict):
        raise ValueError("同义词表应为 JSON 对象")
    for wording, phrases in synonyms.items():
        if not wording.strip():
            raise ValueError("同义词条目名称为空")
        if wording != wording.strip():
            raise ValueError(f"synonyms.json 中的同义词条目 {wording!r} 名称首尾不能有空白")
        if not isinstance(phrases, list) or not all(isinstance(phrase, str) for phrase in phrases):
            raise ValueError(f"同义词条目“{wording}”的值应为文本列表")
    return synonyms


def json_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from value
        for field in value.values():
            yield from json_strings(field)
    elif isinstance(value, list):
        for item in value:
            yield from json_strings(item)


def export_has_path(report: dict) -> bool:
    return any(
        match.group("local_path") is not None
        for value in json_strings(report)
        for match in _EXPORT_LOCATION.finditer(value)
    )


def export_has_private_text(report: dict) -> bool:
    return any(_EXPORT_PRIVATE_TEXT.search(value) for value in json_strings(report))


def validate_results(name: str, expected_ids: set[str], *results: dict) -> None:
    different_ids = set()
    for result in results:
        different_ids.update(result.keys() ^ expected_ids)
    if different_ids:
        raise ValueError(f"{name} 的结果与题目清单不符：{', '.join(sorted(different_ids))}")
    for result in results:
        for qid, row in result.items():
            if not isinstance(row, dict):
                raise ValueError(f"{name} 的 {qid} 结果须为 JSON 对象")
            rank = row.get("rank")
            if "rank" not in row or (rank is not None and (type(rank) is not int or rank <= 0)):
                raise ValueError(f"{name} 的 {qid} 名次无效，须为正整数或 null")
            if "top" in row and "gold_chunks" in row:
                k = ALL_CONFIGS[name][2]
                expected = rank if rank is not None and rank <= k else None
                displayed = next(
                    (index for index, hit in enumerate(row["top"], 1) if hit["chunk"] in row["gold_chunks"]),
                    None,
                )
                if displayed != expected:
                    raise ValueError(f"{name} 的 {qid} 展示顺序与记录名次冲突")


def validate_comparison(left: dict, right: dict) -> None:
    if left["configs"].keys() != right["configs"].keys():
        raise ValueError("两份报告的评测配置不同")
    left_questions, right_questions = (
        {item["id"]: (item["question"], item["gold"]) for item in report["questions"]}
        for report in (left, right)
    )
    different_ids = left_questions.keys() ^ right_questions.keys()
    if different_ids:
        raise ValueError(f"两份报告的题号不同：{', '.join(sorted(different_ids))}")
    changed = [qid for qid in sorted(left_questions) if left_questions[qid] != right_questions[qid]]
    if changed:
        raise ValueError(f"两份报告的问题或标准原句不同：{', '.join(changed)}")

    expected_ids = set(left_questions)
    for name, before in left["configs"].items():
        after = right["configs"][name]
        validate_results(name, expected_ids, before["results"], after["results"])


def compare_reports(left: dict, right: dict) -> None:
    has_held_out = "held_out" in left
    if has_held_out != ("held_out" in right):
        missing = "第二份" if has_held_out else "第一份"
        raise ValueError(f"{missing}报告缺少留出题（held_out）")
    validate_comparison(left, right)
    if has_held_out:
        left_held_out, right_held_out = left["held_out"], right["held_out"]
        validate_comparison(left_held_out, right_held_out)
        print("原有题")
        compare_configs(left["configs"], right["configs"])
        print("留出题")
        compare_configs(left_held_out["configs"], right_held_out["configs"])
    else:
        compare_configs(left["configs"], right["configs"])
    print("这里的“不变”只看指定的前几名。范围外的名次变化仍可能改变推荐。")


def compare_configs(before_configs: dict, after_configs: dict, *, show_displacement: bool = False) -> None:
    better_count = worse_count = same_count = 0
    for name, before in before_configs.items():
        chunking, retriever, k = ALL_CONFIGS[name]
        before, after = before["results"], after_configs[name]["results"]
        better, worse = [], []
        for qid in sorted(before):
            old = reciprocal_rank(before[qid]["rank"], k)
            new = reciprocal_rank(after[qid]["rank"], k)
            if new > old:
                better.append(qid)
            elif new < old:
                worse.append(qid)
        same = len(before) - len(better) - len(worse)
        better_count += len(better)
        worse_count += len(worse)
        same_count += same
        if better or worse:
            print(f"{name}｜变好 {len(better)} 题：{', '.join(better) or '无'}"
                  f"｜变坏 {len(worse)} 题：{', '.join(worse) or '无'}｜不变 {same} 题")
        if show_displacement:
            for qid in worse:
                new_result = after[qid]
                old_rank, new_rank = before[qid]["rank"], new_result["rank"]
                old_ahead = {hit["chunk"] for hit in before[qid]["top"][:old_rank - 1]}
                ahead_count = new_rank - 1 if new_rank is not None else len(new_result["top"])
                new_ahead = []
                # Cutoffs for the same chunking and retriever share a ranking.
                for cutoff in CUTOFFS:
                    if cutoff < k:
                        continue
                    result = after_configs[f"{chunking}/{retriever}/{cutoff}"]["results"][qid]
                    if result["rank"] != new_rank:
                        continue
                    diagnosis = result.get("diagnosis") or {}
                    ahead = diagnosis.get("ahead", [hit["chunk"] for hit in result["top"][:ahead_count]])
                    if len(ahead) > len(new_ahead):
                        new_ahead = ahead
                    if len(new_ahead) >= ahead_count:
                        break
                passed = [chunk_id for chunk_id in new_ahead if chunk_id not in old_ahead]
                warning = "（清单不完整，请用 eval --expand 重新生成报告）" if len(new_ahead) < ahead_count else ""
                print(f"  {qid}｜第 {old_rank} 名 → 第 {new_rank} 名｜新超过标准答案块：{', '.join(passed)}{warning}")
    total = better_count + worse_count + same_count
    print(f"{len(before_configs)} 格，共 {total} 项逐题对比："
          f"变好 {better_count}，变坏 {worse_count}，不变 {same_count}。")


def compare_expansion(report: dict) -> None:
    if "held_out" not in report:
        raise ValueError("单份报告比较需要用 eval --expand 生成报告")
    datasets = (("原有题", report), ("留出题", report["held_out"]))
    for _, dataset in datasets:
        expected_ids = {item["id"] for item in dataset["questions"]}
        for name in ALL_CONFIGS:
            validate_results(name, expected_ids, dataset["configs"][name]["results"])

    print(f"同义词扩展关闭 → 开启（权重 {report['expansion_weight']:g}）")
    for label, dataset in datasets:
        configs = dataset["configs"]
        print(f"{label}（{len(dataset['questions'])} 题）")
        compare_configs(
            {name: configs[name] for name in CONFIGS},
            {name: configs[f"{name}{EXPANDED_SUFFIX}"] for name in CONFIGS},
            show_displacement=True,
        )


def explain(
    documents: dict[str, str], record: dict[str, str], config: str, *,
    expansion_weight: ExpansionWeight = DEFAULT_EXPANSION_WEIGHT,
) -> None:
    chunking, retriever, k = ALL_CONFIGS[config]
    chunks = make_chunks(documents, chunking)
    lookup = {chunk.id: chunk for chunk in chunks}
    expansion = expand_query(record["question"], load_synonyms()) if config.endswith(EXPANDED_SUFFIX) else ""
    ranked = RETRIEVERS[retriever](_chunks_for_scoring(documents, chunks)).rank(
        record["question"], expansion=expansion, expansion_weight=expansion_weight,
    )
    spans = _sentence_spans(documents).get(record["gold"], {})
    result = query_result(
        record, ranked, gold_chunks(chunks, spans), k, retriever=retriever,
        expansion=expansion if expansion_weight else "",
    )
    print(f"{record['id']}｜{config}｜{record['question']}")
    print(f"标准原句：{record['gold']}")
    for pos, hit in enumerate(result["top"], 1):
        chunk = lookup[hit["chunk"]]
        title = " / ".join(chunk.title_path) or "无标题"
        marker = "｜含标准原句" if chunk.id in result["gold_chunks"] else ""
        print(f"{pos}. {chunk.document} [{chunk.start}, {chunk.end})｜片段起点所在章节：{title}｜得分 {hit['score']:.4f}{marker}")
        excerpt = " ".join(chunk.text.split())
        print(f"   {excerpt[:90]}{'…' if len(excerpt) > 90 else ''}")
    rank = result["rank"]
    if rank is not None:
        print(f"首个含标准原句的块排第 {rank} 名。")
    diagnosis = result["diagnosis"]
    if diagnosis is None:
        print(f"命中前 {k} 名。")
        return
    print(f"归因：{diagnosis['reason']}")
    if "tied_score" in diagnosis:
        print(f"第 {k} 名与首个含原句块得分相同：{diagnosis['tied_score']:.4f}")
    if "question_terms" in diagnosis:
        print(f"问题词：{', '.join(diagnosis['question_terms']) or '无'}")
        print(f"原句词：{', '.join(diagnosis['gold_terms']) or '无'}")
    if "ahead" in diagnosis:
        print(f"排在首个含原句块之前的块：{', '.join(diagnosis['ahead'])}")


def parse_expansion_weight(value: str) -> Decimal:
    try:
        weight = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("扩展权重须为数字") from error
    if not weight.is_finite() or not 0 <= weight < 1:
        raise argparse.ArgumentTypeError("扩展权重须在 0 到 1 之间，不含 1")
    return weight


def dense_rankings(
    documents: dict[str, str], records: list[dict[str, str]], chunking: str,
    store: dense.VectorStore, synonyms: dict[str, list[str]], scores: dense.ScoreStore,
) -> tuple[dict[str, dict[str, Ranked]], dict[str, set[str]], int]:
    chunks = make_chunks(documents, chunking)
    scoring_chunks = _chunks_for_scoring(documents, chunks)
    sentences = _sentence_spans(documents)
    keyword = BM25(scoring_chunks)
    vector = dense.DenseIndex(scoring_chunks, store)
    rankings = {name: {} for name in DENSE_METHODS}
    gold = {}
    for item in records:
        qid, question = item["id"], item["question"]
        gold[qid] = gold_chunks(chunks, sentences.get(item["gold"], {}))
        by_keyword = keyword.rank(question)
        by_vector = vector.rank(question)
        merged = dense.reciprocal_rank_fusion([by_keyword, by_vector])
        rankings["bm25"][qid] = by_keyword
        rankings["bm25+expand"][qid] = keyword.rank(question, expansion=expand_query(question, synonyms))
        rankings["dense"][qid] = by_vector
        rankings["hybrid"][qid] = merged
        rankings["hybrid+rerank"][qid] = dense.rerank_by_sentence(question, merged, store)
        rankings["hybrid+cross"][qid] = dense.rerank_by_model(question, merged, scores)
    return rankings, gold, len(chunks)


def build_dense_report(
    documents: dict[str, str], questions: list[dict[str, str]], held_out: list[dict[str, str]],
    store: dense.VectorStore, synonyms: dict[str, list[str]], scores: dense.ScoreStore, *,
    chunking: str = DENSE_CHUNKING,
) -> dict:
    report = {
        "chunking": chunking, "model": dense.MODEL, "rerank_model": dense.RERANK_MODEL,
        "rrf_k": dense.RRF_K, "rerank_top_n": dense.RERANK_TOP_N,
        "datasets": {},
    }
    for label, records in (("original", questions), ("held_out", held_out)):
        rankings, gold, chunk_count = dense_rankings(documents, records, chunking, store, synonyms, scores)
        report["chunk_count"] = chunk_count
        methods = {}
        for name, by_question in rankings.items():
            ranks = {
                qid: next((index for index, (chunk, _) in enumerate(ranked, 1) if chunk.id in gold[qid]), None)
                for qid, ranked in by_question.items()
            }
            methods[name] = {
                "top1": sum(rank == 1 for rank in ranks.values()),
                "recall_at_3": sum(rank is not None and rank <= 3 for rank in ranks.values()),
                "mrr": summarize(ranks, 3)["mrr"],
                "ranks": ranks,
            }
        report["datasets"][label] = {"questions": len(records), "methods": methods}
    return report


def print_dense_report(report: dict, *, per_question: bool) -> None:
    print(f"切块设置 {report['chunking']}，共 {report['chunk_count']} 块；"
          f"向量模型 {report['model']}，重排模型 {report['rerank_model']}。")
    for label, title in (("original", "原有题"), ("held_out", "留出题")):
        dataset = report["datasets"][label]
        total = dataset["questions"]
        print(f"{title}（{total} 题）")
        for name, row in dataset["methods"].items():
            print(f"  {DENSE_METHODS[name]}（{name}）｜排第 1 的 {row['top1']}/{total}"
                  f"｜进前 3 的 {row['recall_at_3']}/{total}｜MRR {row['mrr']:.4f}")
        if per_question:
            names = list(dataset["methods"])
            print("  逐题名次，顺序：" + "、".join(names))
            for qid in dataset["methods"][names[0]]["ranks"]:
                ranks = [dataset["methods"][name]["ranks"][qid] for name in names]
                if len(set(ranks)) > 1:
                    print(f"  {qid}｜" + "、".join("没找到" if rank is None else f"第 {rank} 名" for rank in ranks))
    print("合并用倒数排名融合，细排和重排模型都只重排前 "
          f"{report['rerank_top_n']} 块；这两个数是事先定的，没有对着留出题调。结论仅适用于这组虚构数据。")


def record_embeddings(documents: dict[str, str], questions: list[str], url: str) -> int:
    chunk_sets = [_chunks_for_scoring(documents, make_chunks(documents, chunking)) for chunking in CHUNKINGS]
    record = dense.embed(dense.texts_to_embed(chunk_sets, questions), url)
    EMBEDDINGS.parent.mkdir(exist_ok=True)
    EMBEDDINGS.write_text(json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return len(record["vectors"])


def pairs_to_score(
    documents: dict[str, str], questions: list[str], store: dense.VectorStore,
) -> dict[str, list[str]]:
    """每种切块下，每道题合并后的前几块，就是要交给重排模型读的全部问答对。"""
    pairs: dict[str, list[str]] = {question: [] for question in questions}
    for chunking in CHUNKINGS:
        chunks = _chunks_for_scoring(documents, make_chunks(documents, chunking))
        keyword = BM25(chunks)
        vector = dense.DenseIndex(chunks, store)
        for question in questions:
            merged = dense.reciprocal_rank_fusion([keyword.rank(question), vector.rank(question)])
            pairs[question].extend(chunk.text for chunk, _ in merged[:dense.RERANK_TOP_N])
    return pairs


def record_rerank_scores(documents: dict[str, str], questions: list[str], url: str) -> int:
    pairs = pairs_to_score(documents, questions, dense.VectorStore.load(EMBEDDINGS))
    record = dense.score_pairs(pairs, url)
    RERANK_SCORES.parent.mkdir(exist_ok=True)
    RERANK_SCORES.write_text(
        json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8",
    )
    return len(record["scores"])


def main() -> None:
    parser = argparse.ArgumentParser(prog="python3 -m kbeval", description="知识库检索评测")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("eval")
    evaluation.add_argument("--out", type=Path, required=True)
    evaluation.add_argument("--expand", action="store_true", help="同时评测关闭和开启同义词扩展")
    evaluation.add_argument("--expansion-weight", type=parse_expansion_weight, help="扩展词权重，默认 0.5")
    commands.add_parser("export").add_argument("--out", type=Path, required=True)
    comparison = commands.add_parser("compare")
    comparison.add_argument("a", type=Path)
    comparison.add_argument("b", type=Path, nargs="?")
    explanation = commands.add_parser("explain")
    explanation.add_argument("qid")
    explanation.add_argument("--config", choices=tuple(ALL_CONFIGS), required=True)
    explanation.add_argument("--expansion-weight", type=parse_expansion_weight,
                             help="扩展配置使用报告中的 expansion_weight，默认 0.5")
    dense_command = commands.add_parser("dense", help="比较关键词、向量、合并和细排")
    dense_command.add_argument("--chunking", choices=tuple(CHUNKINGS), default=DENSE_CHUNKING)
    dense_command.add_argument("--per-question", action="store_true", help="列出各方法名次不同的题")
    dense_command.add_argument("--out", type=Path, help="把结果另存为 JSON")
    embedding = commands.add_parser("embed", help="重新录制向量，需要本机有向量模型服务")
    embedding.add_argument("--url", required=True, help="例如 http://127.0.0.1:18500")
    scoring = commands.add_parser("score", help="重新录制重排分数，需要本机有重排模型服务")
    scoring.add_argument("--url", required=True, help="例如 http://127.0.0.1:18501")
    args = parser.parse_args()

    try:
        if args.command in ("dense", "embed", "score"):
            documents, questions = load_data()
            held_out = load_held_out_questions(documents, questions, DATA / "held_out.jsonl")
            if args.command == "embed":
                count = record_embeddings(
                    documents, [item["question"] for item in questions + held_out], args.url,
                )
                print(f"已录下 {count} 条向量：{EMBEDDINGS.relative_to(DATA.parent)}")
                return
            if args.command == "score":
                count = record_rerank_scores(
                    documents, [item["question"] for item in questions + held_out], args.url,
                )
                print(f"已录下 {count} 对重排分数：{RERANK_SCORES.relative_to(DATA.parent)}")
                return
            report = build_dense_report(
                documents, questions, held_out, dense.VectorStore.load(EMBEDDINGS), load_synonyms(),
                dense.ScoreStore.load(RERANK_SCORES), chunking=args.chunking,
            )
            if args.out is not None:
                write_report(args.out, report_payload(report))
            print_dense_report(report, per_question=args.per_question)
            return
        if args.command == "compare":
            first = read_report(args.a)
            if args.b is None:
                compare_expansion(first)
            else:
                compare_reports(first, read_report(args.b))
            return
        documents, questions = load_data()
        held_out_path = DATA / "held_out.jsonl"
        if args.command == "explain":
            record = next((record for record in questions if record["id"] == args.qid), None)
            if held_out_path.is_file():
                if record is None:
                    held_out = load_held_out_questions(documents, questions, held_out_path)
                    record = next((record for record in held_out if record["id"] == args.qid), None)
                else:
                    check_held_out_ids(questions, read_question_records(held_out_path))
            if record is None:
                raise ValueError(f"找不到题号：{args.qid}")
            weight = args.expansion_weight
            if weight is None:
                weight = DEFAULT_EXPANSION_WEIGHT
            elif not args.config.endswith(EXPANDED_SUFFIX):
                raise ValueError("设置扩展权重时须使用以 /expanded 结尾的配置")
            explain(documents, record, args.config, expansion_weight=weight)
            return

        export = args.command == "export"
        if export:
            # Keep the context of URLs and private text split by fixed-width chunks.
            sources = {"documents": documents, "filenames": list(documents), "questions": questions}
            if export_has_path(sources):
                raise ValueError("演示数据含有本机绝对路径")
            if export_has_private_text(sources):
                raise ValueError("演示数据含有隐私信息")
        if args.command == "eval" and args.expand:
            weight = DEFAULT_EXPANSION_WEIGHT if args.expansion_weight is None else args.expansion_weight
            synonyms = load_synonyms()
            held_out = load_held_out_questions(documents, questions, held_out_path)
            original_ids = {item["question"].strip(): item["id"] for item in questions}
            for item in held_out:
                original_id = original_ids.get(item["question"].strip())
                if original_id is not None:
                    raise ValueError(f"留出题 {item['id']} 与原有题 {original_id} 的问题重复")
            report = build_report(documents, questions, include_text=False, synonyms=synonyms,
                                  expansion_weight=weight, held_out=held_out)
        else:
            if args.command == "eval" and args.expansion_weight is not None:
                raise ValueError("设置扩展权重时须同时使用 --expand")
            report = build_report(documents, questions, include_text=export)
        write_report(args.out, report_payload(report))
        if export:
            print(f"已写出演示数据：{args.out}")
        else:
            question_count = f"{len(questions)} 题"
            if "held_out" in report:
                question_count = f"原有 {question_count}及留出 {len(report['held_out']['questions'])} 题"
            print(f"已评测 {len(report['configs'])} 格、{question_count}，报告：{args.out}")
            recommendation = report["recommendation"]
            print(f"推荐 {recommendation['config']}。{recommendation['reason']}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"错误：{error}\n")


if __name__ == "__main__":
    main()
