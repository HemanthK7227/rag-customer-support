# 🎧 RAG Customer Support Agent

A support assistant that answers questions grounded in your own documents,
cites its sources, remembers the conversation, and escalates to a human
when it isn't confident — inspired by [Verba](https://github.com/weaviate/Verba)
and [Multi-Agent RAG Customer Support](https://github.com/ro-anderson/multi-agent-rag-customer-support).

## How it works

```
docs/*.md → chunk → embed → Chroma vector store
user question → retrieve top-k chunks → rerank → answer with citations
                                        (or escalate if retrieval confidence is low)
```

- **Retrieval**: OpenAI embeddings (`text-embedding-3-small`) + Chroma, with a
  lightweight lexical-overlap rerank on top of vector similarity.
- **Guardrails**: the agent is instructed to answer *only* from retrieved
  context, and auto-escalates to a human when the top retrieval score falls
  below `ESCALATION_CONFIDENCE_THRESHOLD`.
- **Memory**: the last 10 conversation turns are kept so follow-up questions
  ("what about after that?") work.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# fill in OPENAI_API_KEY in .env
```

## Usage

```bash
# 1. Index your knowledge base (docs/sample_faq.md is included as an example —
#    replace it with your own docs, or add more files to docs/)
python -m src.ingest

# 2. Chat
python main.py
```

Example:
```
You: How long do refunds take?
Agent: Refunds are processed within 5-7 business days to the original
payment method, provided the request is made within 30 days of purchase
and the product is unused. [source: docs/sample_faq.md]
Sources: docs/sample_faq.md
```

## Evaluation

A small fixed test set (`eval/qa_testset.json`) checks answer correctness
and escalation behavior — this is the repeatable check you'd run whenever
you change the prompt, chunking strategy, or model:

```bash
python -m eval.evaluate
```

Each test case declares phrases the answer must contain (`must_include_any`)
and whether escalation is expected (`must_not_escalate`). Add your own
cases as you expand the knowledge base.

## Project structure

```
rag-customer-support/
├── main.py               # CLI chat loop
├── docs/                 # your knowledge base (markdown/text)
├── eval/
│   ├── qa_testset.json     # fixed Q&A test cases
│   └── evaluate.py          # scores the agent against the test set
├── src/
│   ├── ingest.py          # chunk + embed + store docs in Chroma
│   ├── retriever.py       # vector search + lexical rerank
│   └── agent.py            # answer generation, citations, escalation, memory
├── requirements.txt
└── .env.example
```

## Extending this project

- Swap the rerank step for a real cross-encoder reranker (e.g. Cohere Rerank
  or a local `sentence-transformers` cross-encoder) for better precision.
- Wire `eval/evaluate.py` into the CI workflow (`.github/workflows/ci.yml`)
  once you have a real `OPENAI_API_KEY` secret configured, so every PR is
  checked against the test set automatically.
- Swap Chroma for a hosted vector DB (Pinecone, Weaviate, Qdrant) for
  multi-user / production deployments.

## Skills demonstrated
RAG · vector databases · retrieval & reranking · guardrails · escalation logic · AI evaluation
