<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/LLM-GPT--OSS_120B-blueviolet" />
  <img src="https://img.shields.io/badge/Inference-GROQ-orange" />
  <img src="https://img.shields.io/badge/Vector_Store-ChromaDB-00cec9" />
  <a href="https://github.com/thakursamir0000-star/NovaBot/actions/workflows/ci.yml"><img src="https://github.com/thakursamir0000-star/NovaBot/actions/workflows/ci.yml/badge.svg" /></a>
</p>

<h1 align="center">🚀 NovaBot — AI Book Assistant</h1>

<p align="center">
  <strong>Upload any PDF book and ask questions in plain English — answers come from the book, with citations to the pages they came from, and "I couldn't find this in the book" when the answer isn't there.</strong>
</p>

<p align="center">
  <em>Hybrid retrieval (BM25 + embeddings) · cross-encoder reranking · ChromaDB · Groq · 37–38 / 38 answers correct across runs, 100% refusal on unanswerable questions, citation-checked answers — measured in CI</em>
</p>

<p align="center">
  <a href="https://novabot-hmfpdexedmytfg6ikpju3p.streamlit.app/">
    <img src="https://img.shields.io/badge/🔴_Live_Demo-NovaBot-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo" />
  </a>
</p>

---

**Try it in one click:** open the live demo, press **Try it with a sample book**, and pick one of the example questions. One of them isn't covered by the book, so you can see NovaBot say so.

**An answer with its source and page:**

![NovaBot answering "What does alarm code F-17 mean?" and showing the source passage from page 5](docs/images/cited-answer.png)

**A question the book doesn't cover:**

![NovaBot answering "I couldn't find this in the book" when asked about Wi-Fi in the cabins](docs/images/not-in-the-book.png)

## ✨ Features

- **📄 Any PDF** — page-aware sliding-window chunking; chunks inherit the chapter/section heading they fall under
- **🔍 Hybrid retrieval** — BM25 for exact terms (names, codes, numbers) + MiniLM embeddings for paraphrases, combined by **weighted score fusion** (chosen by the evaluation below); Reciprocal Rank Fusion and single retrievers are selectable for comparison
- **🎯 Cross-encoder reranking** *(optional)* — MS-MARCO MiniLM re-orders the top candidates using the full passage
- **💬 Follow-up questions** — "explain that more" is rewritten into a standalone query from the chat history before searching
- **📑 Checked citations** — every answer cites `[Source N]`; citations to passages that weren't retrieved are flagged, and uncited answers are marked
- **🙅 Honest abstention** — when the passages don't contain the answer, the bot says *"I couldn't find this in the book."*
- **🔒 Private per visitor** — each browser session gets its own ChromaDB collection; collections older than 24 hours are deleted by a clean-up that runs at server start and then at most hourly while the app is in use
- **🛟 Model failover** — if a model is down or retired, the next one answers (Groq or OpenRouter)
- **⏱ Transparent timing** — every answer shows search time, answer time and the rewritten query

## 🏗️ Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> I[ingest.py<br/>pages → overlapping chunks<br/>+ section headings]
    I --> B[BM25 index]
    I --> E[embeddings.py<br/>MiniLM-L6-v2] --> V[(ChromaDB<br/>per-session collection)]
    Q[Question] --> C[llm.condense_question<br/>resolve follow-ups]
    C --> B & V
    B --> F[Weighted fusion]
    V --> F
    F --> R[Cross-encoder rerank<br/>optional]
    R --> G[llm.py<br/>grounded answer + citations<br/>Groq or OpenRouter, with failover]
    G --> K[citation check] --> A[Answer + sources + timing]
```

| Module | Responsibility |
|---|---|
| `ingest.py` | PDF text per page (pypdf), title, sliding-window chunks with page spans and headings |
| `embeddings.py` | One shared sentence-embedding model, normalized vectors |
| `vector_store.py` | `ChromaStore` (per-session collections, top-n HNSW queries, page filters, expiry) and `InMemoryStore` |
| `retrieval.py` | Tokenizer, BM25, semantic search, weighted / RRF fusion, reranking, page scope |
| `llm.py` | Groq / OpenRouter calls with failover, follow-up rewriting, prompt with numbered sources, citation and abstention checks |
| `app.py` | Streamlit UI |
| `evaluation/` | Test document, 44 questions with known answers, evaluation script |

## 📊 Evaluation

NovaBot is evaluated on `evaluation/handbook.txt`, an original 12-page operations handbook for a fictional research station. Because the facts are invented, the LLM can't answer from memory — it has to retrieve them. The 44 questions in `evaluation/questions.jsonl` are:

- **13 keyword questions** that reuse the document's wording ("What does alarm code F-17 mean?"),
- **25 paraphrased questions**, several with almost no words in common with the text ("most frequent way people get hurt" → "most common injury … twisted ankle"),
- **6 unanswerable questions** the handbook doesn't cover ("Is there Wi-Fi in the cabins?").

Each answerable question has an evidence phrase (which passages count as relevant) and the key facts a correct answer must contain.

| Layer | Metrics |
|---|---|
| 1 · Retrieval | Recall@1/3/5, MRR@10, nDCG@5 — overall and for keyword vs paraphrase questions — for BM25, semantic, weighted fusion, RRF, and both with reranking |
| 2 · Answers | Key-fact accuracy · abstention on unanswerable questions · false-abstention rate · citation validity · citation support (a cited passage contains the evidence) · faithfulness (LLM judge checks every claim against the passages) |
| 3 · System | Index build time · retrieval latency p50/p95 per method · answer latency p50/p95 · tokens per answer |

```bash
python evaluation/evaluate.py              # layers 1 + 3 (downloads the embedding and reranker models)
python evaluation/evaluate.py --with-llm   # + layer 2, needs GROQ_API_KEY or OPENROUTER_API_KEY
python evaluation/evaluate.py --doc my_book.pdf --questions my_questions.jsonl
```

CI runs the retrieval evaluation with the real models on every push and posts the table in the run summary. The answer evaluation makes ~80 Groq calls per run, so it doesn't spend quota on every push: start it from **Actions → CI → Run workflow** (pick the answering model there), or let the weekly scheduled run do it; both need a `GROQ_API_KEY` or `OPENROUTER_API_KEY` repository secret (Groq is used when both are set).

### Results

Measured by CI on 2026-11-16, after the page-boundary fix: `all-MiniLM-L6-v2` embeddings, `ms-marco-MiniLM-L-6-v2` reranker, `openai/gpt-oss-120b` via OpenRouter; the handbook cut into 32 chunks, none crossing a page boundary.

**Retrieval** (38 answerable questions)

| Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@5 | Recall@5 keyword | Recall@5 paraphrase | Latency p50 |
|---|---|---|---|---|---|---|---|---|
| BM25 only | 0.816 | 0.842 | 0.868 | 0.836 | 0.823 | 1.000 | 0.800 | < 1 ms |
| Semantic only | 0.842 | 0.974 | 0.974 | 0.912 | 0.905 | 1.000 | 0.960 | 9 ms |
| **Weighted hybrid (default)** | **0.921** | 0.974 | 0.974 | **0.947** | **0.939** | 1.000 | 0.960 | 9 ms |
| RRF hybrid | 0.842 | 0.947 | 0.974 | 0.894 | 0.892 | 1.000 | 0.960 | 9 ms |
| Weighted + rerank | 0.974 | 1.000 | 1.000 | 0.983 | 0.975 | 1.000 | 1.000 | 312 ms |
| RRF + rerank | 0.974 | 1.000 | 1.000 | 0.983 | 0.975 | 1.000 | 1.000 | 308 ms |

What this shows:
- **Keywords alone aren't enough.** BM25 misses 5 of the 25 reworded questions in the top 5; semantic search misses one (#39).
- **Hybrid ranks the right passage first more often** than either retriever alone (Recall@1 0.921 vs 0.842 semantic and 0.816 BM25).
- **Weighted fusion beat RRF here** (MRR 0.947 vs 0.894), so it is the default. RRF gives BM25's ranking an equal vote even on questions where BM25 matches the wrong words.
- **Reranking gives the best ranking** (MRR 0.983, and it brings #39 back into the top 5) but is ~35× slower on CPU, so it stays an option.
- **What the page-boundary fix changed (2026-11-16).** Chunks now stay on one page, so a page-range search can't return text from a page outside the range. On this handbook it also made passages cleaner: Recall@1 0.842 → 0.921 and MRR 0.910 → 0.947 against the 2026-10-31 run. One reworded question dropped out of the top 5 (Recall@5 1.000 → 0.974): #39, *"What is the most frequent way people get hurt here?"*, whose evidence reads *"the most common injury … is a twisted ankle"*. An earlier version of the fix also added query synonyms; they had been taken from the evaluation's own reworded questions, so they were removed before these numbers were measured.
- 38 questions over 32 chunks is small: one question moves Recall by 0.026.

**Answers** (44 questions, weighted hybrid, top-5 passages; CI run of 2026-11-16, `openai/gpt-oss-120b` via OpenRouter)

| Metric | Result |
|---|---|
| Answer accuracy (key facts present) | **0.974** (37 / 38) |
| Says "I couldn't find this in the book" for unanswerable questions | **1.00** (6 / 6) |
| False abstentions (refused an answerable question) | 0.026 (1 / 38: #39, whose passage wasn't retrieved) |
| Faithfulness (LLM judge: every claim supported by the passages) | 0.973 (36 / 37 answers judged) |
| Answers with a citation | **1.00** (37 / 37 answered) |
| Citation validity (no citation to a passage that wasn't retrieved) | 1.00 |
| Citation support (a cited passage contains the evidence) | **1.00** |
| Answer latency p50 / p95 | **0.51 s / 0.81 s** (5.4 s / 6.6 s on Groq's free tier, 2026-10-31) |
| Tokens per answer | ~710 |

How it got here (CI runs, same questions):

| | First run (RRF retrieval, strict citation parser) | 2026-10-29 (weighted retrieval) | 2026-10-31 (hyphen-aware grader, citation prompt) | 2026-11-11 (re-run, same model input) | 2026-11-15 (same model via OpenRouter) | 2026-11-16 (page-boundary chunks) |
|---|---|---|---|---|---|---|
| Answer accuracy | 0.868 | 0.921 | **1.00** | 0.974 | **1.00** | 0.974 |
| False abstentions | 3 / 38 | 0 / 38 | **0 / 38** | 1 / 38 | **0 / 38** | 1 / 38 |
| Answers with a citation | – | 37 / 38 | **38 / 38** | **38 / 38** | **38 / 38** | **37 / 37** answered |
| Citation support | 0.14 | 0.974 | **1.00** | **1.00** | **1.00** | **1.00** |
| Faithfulness (LLM judge) | – | – | **1.00** | 0.973 | **1.00** | 0.973 |
| Latency p50 / p95 | 5.4 s / 11.9 s | 3.7 s / 6.5 s | 5.4 s / 6.6 s | 5.5 s / 6.6 s | **0.53 s / 0.73 s** | **0.51 s / 0.81 s** |

- **Citation support 0.14 → 0.97 was a measurement bug, not better answers.** The first parser only recognised the exact `[Source N]` form, but gpt-oss often writes `【Source 1】`, `[Source 1, 3]` or `【1†source】`. Answers were already judged fully faithful; once the parser accepted these formats, the citations were found.
- **Accuracy and false abstentions improved with the switch to weighted retrieval**, which puts the right passage in front of the LLM more often. LLM output also varies a little between runs (temperature 0.2), so small differences shouldn't be over-read. Latency depends on Groq's load at the time: p50 was 3.7 s in one run and 5.4 s in the next with the same setup.
- **The 3 "wrong answers" in the 2026-10-29 run were grading errors.** The model wrote non-breaking hyphens (`WT‑3`, `IR‑2`, `single‑use` with U+2011), which the key-fact matcher didn't treat as `-`. After the matcher was fixed, the next CI run (2026-10-31) scored 38 / 38. The one uncited answer (#41) was correct too; the prompt now asks for a citation after every sentence, and in that run every answer had one.
- **The 2026-11-11 dip is run-to-run variation.** The evaluation's 60-word passages (at most 433 characters) fit the excerpt budget, so the model received exactly the same input as on 2026-10-31; one answerable question was refused this time. Read the accuracy as 37–38 / 38 rather than a fixed 1.00.
- **OpenRouter gives the same quality, about 10× faster (2026-11-15).** The same `openai/gpt-oss-120b` through OpenRouter (hosts that don't store prompts, Google Vertex skipped) scored 38 / 38 in CI, every answer cited and judged faithful, with retrieval scores identical to the 2026-10-31 run. Answer latency p50 dropped from ~5.5 s on Groq's free tier to 0.53 s, and p95 from 6.6 s to 0.73 s. A local run the same day scored 37 / 38 (it refused #43, on single-use packaging, which the CI run answered), so the 37–38 / 38 reading above still holds. A run's ~80 LLM calls (answers plus the judge) cost about $0.007.
- **2026-11-16: the one miss comes from retrieval, not the LLM.** After the page-boundary fix, #39 is the only question whose passage isn't in the top 5, and the model said it couldn't find the answer, which is the right behaviour when the passage isn't there. Reranking puts that passage back in the top 5. The judge also marked one answer as not fully supported: #43 said the policy prohibits "all throwaway packaging", while the handbook only says "zero single-use plastics".
- The CI summary lists the remaining misses and uncited answers for each run.

**Evidence at the app's chunk size.** The evaluation above uses 60-word passages, but the app's default is 500 words (about 3,000 characters), and the answer prompt includes at most 1,500 characters of each passage. An external review found the prompt used to take each passage's *first* characters, so a correctly retrieved answer could be cut off. Checked without an LLM on the same 38 questions, at 500-word chunks with all passages retrieved:

| What each passage contributes to the prompt | Evidence in the prompt |
|---|---|
| First 1,200 characters (before) | 19 / 38 |
| The sentence window sharing the most question words | 33 / 38 |
| **Window around the best-matching sentence, rarer words weighted, plurals folded (current)** | **37 / 38** |

The remaining miss was a paraphrase with almost no words in common with its evidence. Since the page-boundary fix, the test checks this with the app's real embedding model and the five passages it retrieves: all 38 questions now have their evidence in the prompt, and the test requires at least 37. The heuristic was tuned on these same questions, so expect a little less on new documents.

## 🚀 Getting Started

```bash
git clone https://github.com/thakursamir0000-star/NovaBot.git
cd NovaBot
python -m venv venv
venv\Scripts\activate            # Windows  (source venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
```

Create a `.env` file with one of the two keys:

```env
GROQ_API_KEY=your_groq_api_key_here        # free tier, daily token caps
OPENROUTER_API_KEY=your_openrouter_key     # paid, no daily cap
# LLM_PROVIDER=openrouter                  # only needed when both keys are set (default: Groq)
```

On OpenRouter the same model names are used. Requests only go to hosts that don't store or train on prompts (`data_collection: "deny"`), and Google Vertex is skipped because it returned broken output for `gpt-oss-120b` when tested on 15 Nov 2026. For a public deployment, use a separate OpenRouter key with a credit limit, because every visitor's question is paid from it.

```bash
streamlit run app.py
```

Open http://localhost:8501, upload a PDF, and ask away. A local `./chroma_db/` folder is created automatically (git-ignored).

### Settings (sidebar)

| Setting | Default | Notes |
|---|---|---|
| Sources to retrieve | 5 | Passages given to the LLM |
| Retrieval method | Hybrid — weighted | Also: RRF hybrid, BM25 only, semantic only |
| Chunk size | 500 words | Changing it builds a new index (the old vectors are never reused for differently cut chunks) |
| Chunk overlap | 100 words | Capped at half the chunk size |
| Cross-encoder reranking | Off | More precise, slower |
| Page-range scope | Off | Search only selected pages |

Environment variables: `LLM_PROVIDER` (`groq` or `openrouter`), `GROQ_MODEL` (default `openai/gpt-oss-120b`), `GROQ_FALLBACK_MODELS` (comma-separated, default `openai/gpt-oss-20b,qwen/qwen3.8-27b`; both model settings apply on OpenRouter too), `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`).

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The 78 tests run without an API key: a fake LLM client, a hashing stand-in for the embedding model, and real ChromaDB in a temporary folder. The one exception to the stand-in is the evidence check at the app's chunk size, which uses the real `all-MiniLM-L6-v2` model (CI caches it). They cover chunking (chunks never cross a page), page-range scoping, tokenization, every retrieval method and both fusions, keyword search on one- and two-passage documents, reranker input, index reuse, per-session isolation and expiry, which part of a long passage reaches the prompt (including that evidence check), citation and abstention checks, model failover (including failures mid-stream), provider choice and OpenRouter request settings, the evaluation metrics, and Streamlit app tests that click **Re-index** and try the sample book.

## 🧠 Design notes

- **Why weighted fusion over RRF?** RRF was the first default because it needs no tuning, but the evaluation showed weighted fusion (0.4 BM25 / 0.6 semantic, each min-max normalized) ranks the right passage higher (MRR 0.910 vs 0.866 when it was chosen; 0.947 vs 0.894 after the page-boundary fix), so the default followed the data.
- **Why a fixed abstention sentence?** It makes "doesn't hallucinate when the book has no answer" measurable.
- **Why chunk settings in the document ID?** The same PDF cut differently is a different index; reusing vectors across chunkings silently returns the wrong passages.
- **What was removed:** an LDA "topic boost" (worth at most 1.5% of the score and zero on PDFs without "Chapter N" headings) and the unused "hierarchical tree", along with their scikit-learn and NLTK dependencies.

## ⚠️ Limitations

- Scanned PDFs (images) have no extractable text; OCR isn't included.
- The evaluation document is small (12 pages); results on long books will differ — run the script on your own PDF and questions.
- The faithfulness judge is the same model family that writes the answers.
- Embeddings are English-focused (MiniLM).
