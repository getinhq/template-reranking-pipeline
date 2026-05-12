# Precision Reranking Pipeline

## Objective
Retrieving the top-k vectors from a Vector Database is incredibly fast, but it is often inaccurate for complex queries because standard embeddings compress an entire paragraph into a single point in space.

A **Cross-Encoder Reranker** is much slower, but highly precise, because it feeds the `(Query, Document)` pair into a Transformer model simultaneously to calculate an exact relevance score.

In this challenge, you will build a 2-stage pipeline:
1. Assume a fast Vector DB has already retrieved 50 "okay" candidate chunks.
2. Use a local Cross-Encoder to rerank those chunks.
3. Return only the highly precise Top-5 chunks to send to the LLM.

## Instructions
1. Open `reranker.py`.
2. Implement `rerank_documents(query, documents, top_k)`.
   - Iterate through the `documents` and create a list of pairs: `[(query, doc1), (query, doc2), ...]`.
   - Pass this list of pairs to `self.reranker.predict()` to get a list of float scores.
   - Sort the original `documents` list based on these scores in descending order (highest score first).
   - Return the top `top_k` documents.
3. Run tests using `pytest` to verify your pipeline successfully elevates the correct buried documents to the top!

## Setup
```bash
pip install -r requirements.txt
```

## Running Tests
```bash
pytest test_reranker.py
```
