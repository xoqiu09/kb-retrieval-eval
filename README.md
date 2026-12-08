# 知识库检索评测

客服团队调整知识库搜索后，需要知道坐席能否找到正确的退换货或保修条款，以及哪些问题变得更难查。

- 用带标准原句的客服问题，对比文档分段和搜索方法。
- 看哪种设置更常找到正确段落，逐题列出哪些变好、哪些变差。
- 解释为什么漏掉答案，并标出搜索结果在原文中的位置。

## 怎么验证的

运行 `python3 -m unittest`，85 项全部通过。测试用手算核对命中率和排名指标，也验证分段重叠能找回被切断的答案。

在隔离副本里故意取消分段重叠、改错排名公式、让 BM25 忽略段落长度，对应测试都按预期失败。

开启同义词扩展后，按题号去重，至少在一组设置中前 k 名的命中情况或名次有变化的是原题 2/40、留出题 0/8。8 道留出题中，只有 H01 实际补入了搜索词“配送”，它的名次没有变化。写词表时参考过原题的漏检案例，原题上的收益可能偏乐观。

## 快速运行

[在线演示](https://xoqiu.cn/retrieval-demo/index.html) · [GitHub 仓库](https://github.com/xoqiu09/kb-retrieval-eval)

克隆后在仓库根目录运行。先生成评测报告，再用两种切块设置解释第 7 题。

```sh
python3 -m kbeval eval --out ./retrieval-report.json
python3 -m kbeval explain Q07 --config fixed-200-0/bm25/3
python3 -m kbeval explain Q07 --config fixed-200-50/bm25/3
```

无重叠时，排第 1 的片段保留了城区条件和截止时间，开头少了[标准原句](data/kb/delivery.md#L11)里的“加”字。因为没有片段包含完整原句，评测将它计为漏检。保留 50 字重叠后，含完整原句的片段排第 1。

数据全是虚构的，没有真实用户参与。关键词评测不用模型；后加的向量检索和重排各用一个开源模型（bge-small-zh-v1.5 和 bge-reranker-v2-m3），算好的向量和重排分数已录在仓库里，运行时不需要模型，也不联网。我负责设定需求和验收标准，指导 AI 编程工具实现。

## English overview

After a search change, can support agents still find the right returns or warranty policy? This tool compares ways to split and search policy documents. For each question, it shows where the passage containing the full policy sentence ranks, points to the source and explains misses.

The setting selected on the 40 original questions added synonyms to searches. It ranked the correct passage first for all 40. On 8 questions set aside for a separate check, the same setting ranked it first for 3 and in the top three for all 8.

All 85 automated tests passed, including checks against scores calculated by hand. Deliberately removing the overlap between passages made the corresponding test fail.

The policies and questions are fictional. The evaluation covered search only and involved no real users. The keyword evaluation uses no model. The vector search and reranking added later use two open-source models (bge-small-zh-v1.5 and bge-reranker-v2-m3); their vectors and scores are recorded in the repository, so every command runs offline without the models. I set the requirements, defined the acceptance criteria and directed AI coding tools during development.

## 怎么运行

从仓库根目录运行。使用 Python 3.10 或更高版本，自带标准库即可离线运行。下面的 JSON 写到 macOS 和 Linux 的 `/tmp`，可以把 `--out` 换成你有写权限的位置。更换路径时，先创建输出文件的上一级目录，运行 `compare` 时使用实际写出的报告路径。

跑两次完整评测，分别留下报告。每份报告包含 3 种切块方式、2 种检索器、3 个排名截点，共 18 格。`configs` 下有每格的 Recall、MRR、靠后命中和逐题结果，文件末尾是推荐设置及理由。

```sh
python3 -m kbeval eval --out /tmp/kbeval-w19p1-a.json
python3 -m kbeval eval --out /tmp/kbeval-w19p1-b.json
```

逐题比较两份报告。第二份在前 k 名内排得更高或从未命中变成命中，算变好。反过来算变坏。两次都在前 k 名之外算不变。示例用同一份语料连续跑两次，结果应该全部不变。有改动时可替换为改动前后的报告。两份报告需使用相同的配置和题号，每个题号的问题和标准原句也必须相同。

```sh
python3 -m kbeval compare /tmp/kbeval-w19p1-a.json /tmp/kbeval-w19p1-b.json
```

终端只逐格列出有变化的设置，最后给出总数。要在一次比较里看到变好和变坏，先用 `--expand` 生成一份同时包含关闭和开启同义词扩展结果的报告，再把这份报告交给 `compare`。同义词扩展会把相关说法补进搜索词。

```sh
python3 -m kbeval eval --expand --out /tmp/kbeval-expanded.json
python3 -m kbeval compare /tmp/kbeval-expanded.json
```

原有 40 题中，`heading/bigram/1` 这一格显示 Q34 变好、Q39 变坏。另有 8 道留出题单独列出，18 格里的 144 项对比都不变。

[快速运行](#快速运行)中的 Q07 命令用 `切块/检索器/k` 指定配置。取值分别为 `heading`、`fixed-200-0`、`fixed-200-50`，`bm25`、`bigram`，以及 `1`、`3`、`5`。

解释扩展配置时，将报告中的 `expansion_weight` 传给 `--expansion-weight`，以复现原报告的排名。上一步生成的扩展报告使用默认权重 `0.5`。

```sh
python3 -m kbeval explain Q34 --config fixed-200-50/bm25/3/expanded --expansion-weight 0.5
```

这条命令导出基础评测结果和虚构块原文，块的来源只记录文档文件名，重复导出逐字节一致。网站的构建脚本会合并同义词对照结果，并补上数据来源和提交版本，生成演示页读取的文件。

```sh
python3 -m kbeval export --out /tmp/kbeval-w19p1-demo.json
```

运行验收测试。

```sh
python3 -m unittest -v
```

## 换了说法还能不能找到

关键词检索只认字面。用户换一种说法，比如把“外箱及缓冲材料”说成“纸箱和里面垫的泡沫”，正确段落就容易排到后面。这一步加了四样东西，用同一套 48 道题量前后变化：

- 向量检索：用一个小型中文向量模型把每块资料和每个问题各变成 512 个数，意思相近的离得近，按远近排名。
- 混合检索：把关键词名单和向量名单合成一份。用倒数排名融合，每份名单里第 r 名得 1/(60+r) 分，两边得分相加。
- 逐句细排：只看合并后的前 10 块，把每块拆成句子，按块里最像问题的那一句重新排。不用额外的模型。
- 重排模型：同样只看前 10 块，把问题和每一块成对交给专门的重排模型读，按它打的相关分重新排。

```sh
python3 -m kbeval dense --per-question
```

用推荐的切块设置（每段 200 字、重叠 50 字，共 17 块），正确段落排第 1 的题数如下：

| 方法 | 原有 40 题 | 换了说法的 8 道留出题 |
| --- | --- | --- |
| 关键词 | 39 | 3 |
| 关键词加同义词表 | 40 | 3 |
| 向量 | 35 | 7 |
| 关键词和向量合并 | 39 | 5 |
| 合并后逐句细排 | 37 | 7 |
| 合并后用重排模型 | 37 | 8 |

怎么读这张表：

- 向量检索把留出题从 3 道提到 7 道，但原有题从 39 道掉到 35 道。原有题的问法贴近原文用词，关键词本来就占优。
- 合并之后原有题回到 39 道，留出题是 5 道。两边各取了一部分好处，没有一边全拿。
- 再加逐句细排，留出题到 7 道，原有题掉到 37 道（Q03、Q05 从第 1 名掉到第 2 名）。细排用的仍是同一个向量模型，只是比到句子，所以它继承了向量在字面题上的弱点。
- 换成专门的重排模型，留出题 8 道全部排第 1，是六种方法里唯一做到的。原有题同样是 37 道，掉的是 Q05 和 Q25，各从第 1 名到第 2 名。
- 8 道留出题在六种方法下都进了前 3。差别只在第 1 名。
- 没有一种方法在两组题上都最好。要选哪一种，取决于真实用户的问法更像哪一组，这需要真实问题来判断，这组虚构数据回答不了。

换成按标题切块（`--chunking heading`，24 块）时，合并后留出题 8 道全部排第 1，原有题 39 道；再用重排模型，40 道原有题和 8 道留出题全部排第 1。切块方式对结果的影响和检索方法一样大。这是两组题都看过之后才发现的，不能当作事先选定的设置来报。

几点限制：

- 合并用的 60 和细排看的前 10 块是事先定的，没有对着留出题调。留出题只有 8 道，一道题就是 12.5 个百分点，数字只能说明方向。
- 重排模型是 bge-reranker-v2-m3。三种切块、48 道题、每题前 10 块，一共 1250 对问答，在一台 Mac Studio 上录完用了 16 秒；向量检索的向量可以提前算好，重排的每一对只能等问题来了再算。逐句细排保留下来作对照。
- 向量存成半精度小数，录在 `data/embeddings/`。知识库或题目改了以后，要在本机起一个向量模型服务再运行 `python3 -m kbeval embed --url http://127.0.0.1:18500` 重新录制；重排分数录在 `data/rerank/`，用 `python3 -m kbeval score --url http://127.0.0.1:18501` 重新录制。缺了哪段文字的向量或哪一对的分数，`dense` 会报错而不是猜。

## 结果怎么看

- 标题切块以可见的 Markdown `#` 系列标题为边界。只有栏目名且紧接子标题的片段跳过，标题中的完整句子和子段的完整标题路径都会保留。定长切块按 200 个 Unicode 字符滑动，标题路径取块起点处的路径。位置从原文第 0 个字符开始，含起点、不含终点。
- BM25 用中文单字和相邻两字作为词，英文和数字串转小写后按整词计分。二元组检索数问题和块共有的不同相邻字符对。两者都用可见文字给候选块打分，包括零分块。去掉注释后只剩空白的块不参与排名，也不计入报告块数。同分按文档名和块起点排序。
- 每道题取第一个完整包含原句的块。Recall@k 是它出现在前 k 名的题所占比例。MRR 是所有题的倒数排名平均值，排名取自全部结果，无完整块的题计 0。靠后命中指排第 2 至第 k 名的题。
- 未命中时先检查有没有块完整包含原句。没有就归为“答案被切断”。如果首个含原句的块排在前 k 名之外，且得分低于第 k 名，就按当前检索器的规则检查问题与原句是否重合，BM25 用分词，bigram 用相邻字符对。没有重合就列出两组词或字符对，有重合就列出排在首个含原句块之前的块。
- 先比 Recall@3，再比 MRR，最后选块数较少的设置。三项都相同时按矩阵顺序取第一项。只比较关闭同义词扩展的设置时，`heading/bigram/3` 和 `fixed-200-50/bm25/3` 都命中 39/40 题，前者的 MRR 为 0.97750，后者为 0.97667，因此推荐前者。用 `eval --expand` 按默认权重同时比较关闭和开启扩展的设置时，推荐 `fixed-200-50/bm25/3/expanded`（每段 200 字、重叠 50 字、用 BM25 并开启同义词扩展），40 道原题的标准原句都排在第 1 名。同一设置用于另外 8 道留出题时，只看第一条能找到 3 道的完整原句，看前三条能找到全部 8 道。推荐只适用于这组虚构数据。

## 代表性测试

- `test_heading_paths_and_source_ranges` 逐块检查嵌套标题的路径和对应原文。
- `test_fixed_windows_keep_exact_overlap_and_tail` 检查 0 和 50 字重叠、块起点的标题路径，以及最后一块保留末字。
- `test_q07_overlap_recovers_a_split_gold_sentence` 检查同一原句在无重叠时被切断，重叠 50 字后能被完整检出。
- `test_bm25_matches_three_document_hand_calculation` 用三个短文档的手算分数和顺序检查 BM25，短文档应排在词出现次数更多的长文档之前。
- `test_recall_and_mrr_match_hand_calculation` 检查 k 为 1、3、5 时的手算 Recall、MRR 和靠后命中，确认 MRR 使用完整排名。
- `test_eval_matrix_and_gold_are_independent_of_retriever` 检查 6 篇文档、40 题、18 格，按原文范围重算标准块，并核对两种检索器对 Q03 的不同排名。
- `test_eval_uses_the_requested_recall_cutoff` 检查同一排名在不同 k 下的报告 Recall。
- `test_recommendation_prefers_mrr_when_recall_ties` 检查 Recall@3 相同时，MRR 较高的设置优先，即使它的块数更多。
- `test_eval_is_byte_identical_after_rerun` 用两次 CLI 评测检查报告逐字节一致。
- `test_compare_reports_changes_and_counts` 检查 k 为 1 和 3 时变好、变坏和不变的题数及变化题号。
- `test_compare_rejects_changed_question_or_gold` 检查同一题号的问题或标准原句变化时，终端报出题号并停止比较。
- `test_explain_prints_each_diagnosis_with_evidence` 检查三类归因及终端给出的词或排在前面的块。
- `test_export_is_stable_and_uses_only_public_corpus_sources` 检查重复导出、块原文来源，以及 JSON 文本里的绝对路径和常见隐私信息。
- `test_export_privacy_check_rejects_paths_and_phones_in_prose` 确认隐私检查能识别句中绝对路径和紧贴汉字的合成手机号。
- `test_reciprocal_rank_fusion_by_hand` 用三块资料、两份名单的手算分数检查合并的得分和顺序。
- `test_reorders_only_the_head_by_best_sentence` 检查细排只动前几块，按块里最像问题的一句排，后面的名次原样保留。
- `test_recording_covers_every_chunk_sentence_and_question` 检查录好的向量正好覆盖三种切块的每一块、每一句和 48 道题，不多不少。
- `test_recorded_results` 把上表的数字逐格钉住，向量文件或算法一变就会失败。
- `test_recorded_scores_cover_exactly_the_pairs_sent_to_the_rerank_model` 检查录好的重排分数正好是每题合并后前 10 块的那些问答对，不多不少。

## 本里程碑的范围

只评测检索。没有接入生成答案的大模型，没有用向量数据库（13 到 24 块资料直接逐块比较），未做网页或答案生成。向量检索、合并和细排见上面“换了说法还能不能找到”一节。
