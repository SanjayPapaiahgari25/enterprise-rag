# Enterprise RAG

Search a PDF by meaning and trace each match back to the source file, page and character range. The current pipeline returns ranked passages with cosine scores. Answer generation and automatic citations are on the roadmap.

## What works

| Component | Verified behavior |
| --- | --- |
| PDF loader | PyMuPDF extracts text, skips blank pages and preserves the original one-based page numbers. |
| Chunking | Fixed-size windows default to 500 characters with 50 characters of overlap. Each chunk retains its document ID, source, page, chunk index and page-relative offsets. |
| Embeddings | The default Sentence Transformers model, `all-MiniLM-L6-v2`, encodes batches into 384-dimensional vectors. |
| Retrieval | NumPy scores every chunk, selects top candidates with `argpartition` and sorts them by descending score. Each result pairs a chunk with its score. |
| Qdrant collection setup | Creates a single unnamed cosine vector collection or validates an existing one. Rejects incompatible dimensions, distance metrics and named vectors. |

**Branch status on 20 December 2026.** Chunk-level search is on `master`. The [Qdrant feature branch](https://github.com/SanjayPapaiahgari25/enterprise-rag/tree/feat/qdrant-collection) adds collection management and nine test cases. Its full test run passed 103 tests with five warnings. The PDF pipeline still searches in memory.

## Run a search

Use Python 3.12 or later and uv. Run these commands from the repository root. The first model load requires a network connection unless the weights are cached.

```bash
uv sync --locked
```

Replace `sample.pdf` with a text-based PDF and adapt the question to its contents.

```python
from src.embeddings.encoder import EmbeddingService
from src.ingestion.pipeline import ingest_pdf

encoder = EmbeddingService()
retriever = ingest_pdf("sample.pdf", encoder, chunk_size=500, overlap=50)
query = encoder.encode(["Which organ pumps blood throughout the body?"])[0]

for result in retriever.search(query, top_k=3):
    chunk = result.chunk
    print(chunk.source, chunk.page_number, chunk.start_char, chunk.end_char)
    print(round(result.score, 3), chunk.text)
```

Save the example as `demo.py` in the repository root and run `uv run python demo.py`. Keep private PDFs out of Git.

## How to verify a match

The integration fixture contains text on pages 1 and 3 and a blank page 2. With 60-character chunks and 20 characters of overlap, the stride is 40. The heart question retrieves the passage on page 3 at offsets `[80, 127)`. To verify the result, compare the returned text with `page.text[80:127]` on the extracted third page. These offsets refer to characters in the extracted page, so slicing PDF file bytes would give the wrong content.

A second invariant matters for ranking. Embedding row i must describe chunk i. Matching row counts alone cannot detect a permutation. The pipeline tests check the order sent to the encoder and the source text returned by a real search.

## Tests

```bash
uv run python -m pytest -q
uv run python -m pytest tests/ingestion/test_pipeline.py -v
uv run python -m pytest tests/vector_store/test_qdrant_store.py -v
```

The final command requires the Qdrant feature branch or a checkout containing its changes. The collection tests use a fresh in-memory Qdrant client. One test inserts a point, initializes the store again and checks its ID, vector and payload. This catches accidental recreation. Persistence across process restarts remains unverified.

## Roadmap

Check an item when its acceptance test passes. Move the feature into the table above once it lands on the default branch.

- [ ] **Stable point IDs and batch upserts.** Ingest the same PDF twice and verify that the point count stays constant and every payload maps to the correct chunk.
- [ ] **Qdrant retrieval and filters.** Return ranked chunks through the same search contract as the NumPy baseline. Verify that a source filter excludes other files.
- [ ] **Persistence and document updates.** Close and reopen the store, search without re-encoding the PDF, then replace a document and verify that stale chunks disappear.
- [ ] **Hybrid search and reranking.** Test an exact error code and a paraphrased question against dense search, BM25, reciprocal rank fusion and a reranker.
- [ ] **Reproducible evaluation.** Use labeled queries to report Recall@K, MRR, nDCG and latency percentiles alongside dataset size, hardware and model version.
- [ ] **Grounded generation.** Link answers to supporting pages and decline an answer when the evidence is insufficient.
- [ ] **Multi-step retrieval.** Compare evidence across two documents and enforce a retry limit when a source is missing.
- [ ] **API and deployment.** Provide a documented FastAPI startup path, automated tests, readiness checks, tenant isolation tests, metrics and a repeatable load test.