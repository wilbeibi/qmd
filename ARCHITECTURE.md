# QMD Architecture Deep Dive

A comprehensive guide to understanding the QMD codebase for learning RAG systems and forking.

## Table of Contents

1. [Overview](#overview)
2. [Core Components](#core-components)
3. [Data Model](#data-model)
4. [Search Pipeline](#search-pipeline)
5. [Design Decisions & Tradeoffs](#design-decisions--tradeoffs)
6. [Key Algorithms](#key-algorithms)
7. [Extension Points](#extension-points)

---

## Overview

QMD is a **local-first hybrid search system** for markdown documents. It combines:

- **BM25 keyword search** (SQLite FTS5)
- **Vector semantic search** (sqlite-vec + local embeddings)
- **Cross-encoder reranking** (Qwen3-Reranker)
- **Query expansion** (fine-tuned LLM)

All inference runs locally via `node-llama-cpp` with GGUF models.

### Why These Choices?

| Choice | Rationale |
|--------|-----------|
| SQLite | Single-file DB, no server, built-in FTS5, portable |
| sqlite-vec | Vector search in same DB, no separate vector store |
| node-llama-cpp | Local inference, privacy, no API costs, works offline |
| Bun runtime | Fast startup, native SQLite bindings, TypeScript |

---

## Core Components

### File Structure

```
src/
├── qmd.ts        # CLI entry point, argument parsing, command dispatch
├── store.ts      # Data access layer, all database operations
├── llm.ts        # LLM abstraction (embeddings, generation, reranking)
├── collections.ts # YAML config management for collections
├── formatter.ts  # Output formatting (JSON, CSV, XML, CLI, etc.)
└── mcp.ts        # Model Context Protocol server for Claude integration
```

### Component Responsibilities

#### `store.ts` - The Data Layer (2,500+ lines)

The heart of the system. Manages:

```typescript
// Factory pattern - creates isolated store instances
const store = createStore("/path/to/db.sqlite");

// Exposes all operations through the store object
store.searchFTS(query, limit);      // BM25 search
store.searchVec(query, model, limit); // Vector search
store.findDocument(path);           // Document retrieval
store.insertEmbedding(...);         // Vector storage
```

**Key Design**: Content-addressable storage separates content from file paths:

```
┌─────────────────┐     ┌─────────────────┐
│   documents     │────▶│    content      │
├─────────────────┤     ├─────────────────┤
│ collection      │     │ hash (PK)       │
│ path            │     │ doc (body)      │
│ hash (FK)  ─────┼────▶│ created_at      │
│ active          │     └─────────────────┘
└─────────────────┘
```

**Why?** Deduplication. If the same file content appears in multiple places, it's stored once.

#### `llm.ts` - Local LLM Interface (1,200 lines)

Wraps `node-llama-cpp` with lifecycle management:

```typescript
class LlamaCpp implements LLM {
  // Lazy loading - models load on first use
  private async ensureEmbedModel(): Promise<LlamaModel>
  private async ensureRerankModel(): Promise<LlamaModel>

  // Core operations
  async embed(text: string): Promise<EmbeddingResult>
  async expandQuery(query: string): Promise<Queryable[]>
  async rerank(query: string, docs: RerankDocument[]): Promise<RerankResult>
}
```

**Session Management** prevents resource conflicts:

```typescript
// Sessions ensure models stay loaded during operations
await withLLMSession(async (session) => {
  const expanded = await session.expandQuery(query);
  const embeddings = await session.embedBatch(texts);
  const reranked = await session.rerank(query, docs);
});
```

#### `qmd.ts` - CLI & Orchestration (2,700+ lines)

Coordinates everything:

```
User Input → parseArgs → Command Router → Store/LLM Operations → Formatter → Output
```

---

## Data Model

### Database Schema

```sql
-- Source of truth for document content (content-addressable)
CREATE TABLE content (
  hash TEXT PRIMARY KEY,        -- SHA256 of content
  doc TEXT NOT NULL,            -- Full document body
  created_at TEXT NOT NULL
);

-- File system mapping (can have multiple paths → same hash)
CREATE TABLE documents (
  id INTEGER PRIMARY KEY,
  collection TEXT NOT NULL,     -- Collection name from YAML
  path TEXT NOT NULL,           -- Relative path within collection
  title TEXT NOT NULL,          -- Extracted from first heading
  hash TEXT NOT NULL,           -- References content.hash
  active INTEGER DEFAULT 1,     -- Soft delete flag
  UNIQUE(collection, path)
);

-- FTS5 virtual table for BM25 search
CREATE VIRTUAL TABLE documents_fts USING fts5(
  filepath,                     -- collection/path for filtering
  title,
  body,
  tokenize='porter unicode61'   -- Porter stemmer + Unicode
);

-- Embedding metadata (tracks chunks per document)
CREATE TABLE content_vectors (
  hash TEXT NOT NULL,           -- References content.hash
  seq INTEGER NOT NULL,         -- Chunk sequence number
  pos INTEGER NOT NULL,         -- Character position in document
  model TEXT NOT NULL,          -- Which model generated this
  PRIMARY KEY (hash, seq)
);

-- sqlite-vec virtual table for cosine similarity
CREATE VIRTUAL TABLE vectors_vec USING vec0(
  hash_seq TEXT PRIMARY KEY,    -- "hash_seq" composite key
  embedding float[768] distance_metric=cosine
);
```

### Virtual Path System

Documents are addressed with virtual paths:

```
qmd://collection-name/path/to/file.md
      └─────┬──────┘ └──────┬───────┘
       collection      relative path
```

**Why virtual paths?**
- Portable across machines (not tied to absolute paths)
- Collections can be moved/renamed
- Clean API for Claude/MCP integration

---

## Search Pipeline

### Simple Search: `qmd search` (BM25 only)

```
Query → buildFTS5Query() → SQLite FTS5 MATCH → Score Normalization → Results
```

Score normalization converts FTS5's negative BM25 scores to [0,1]:
```typescript
// BM25 in SQLite: lower (more negative) = better match
// -10 is strong, -2 is weak
const score = 1 / (1 + Math.abs(bm25_score));
// Result: 0.09 → weak, 0.5 → medium, 0.91 → strong
```

### Vector Search: `qmd vsearch`

```
Query → formatQueryForEmbedding() → Embed → sqlite-vec cosine → Results
```

**Document Formatting** uses nomic-style prefixes:

```typescript
// Query embedding
formatQueryForEmbedding(query)
// → "task: search result | query: your search terms"

// Document embedding
formatDocForEmbedding(text, title)
// → "title: Document Title | text: document content..."
```

**Why different formats?** Asymmetric retrieval - queries are short, documents are long. Prefixes help the model understand the task.

### Hybrid Search: `qmd query` (The Full Pipeline)

This is where it gets interesting. The full pipeline:

```
                                ┌────────────────────┐
                                │   User Query       │
                                └─────────┬──────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │  Initial BM25 Search  │
                              │  (20 results)         │
                              └───────────┬───────────┘
                                          │
                         ┌────────────────┴────────────────┐
                         │  Check Signal Strength          │
                         │  topScore ≥ 0.85 AND            │
                         │  (topScore - secondScore) ≥ 0.15│
                         └────────────────┬────────────────┘
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    │ Strong Signal       │                     │ Weak Signal
                    ▼                     │                     ▼
         ┌──────────────────┐             │          ┌──────────────────┐
         │ Skip Expansion   │             │          │ Query Expansion  │
         │ Use original     │             │          │ LLM generates:   │
         │ query only       │             │          │ - lex variants   │
         └────────┬─────────┘             │          │ - vec variants   │
                  │                       │          │ - hyde variants  │
                  │                       │          └────────┬─────────┘
                  │                       │                   │
                  └───────────────────────┼───────────────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │   Parallel Search     │
                              │                       │
                              │  ┌─────────────────┐  │
                              │  │ FTS (each lex)  │  │
                              │  └─────────────────┘  │
                              │  ┌─────────────────┐  │
                              │  │ Vec (each vec)  │  │
                              │  └─────────────────┘  │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │  Reciprocal Rank      │
                              │  Fusion (RRF)         │
                              │                       │
                              │  Original: 2x weight  │
                              │  Expanded: 1x weight  │
                              │  k=60                 │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │  Chunk Selection      │
                              │  (Best chunk per doc) │
                              │                       │
                              │  Top 40 candidates    │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │  Cross-Encoder        │
                              │  Reranking            │
                              │                       │
                              │  Qwen3-Reranker       │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │  Position-Aware       │
                              │  Score Blending       │
                              │                       │
                              │  Rank 1-3:  75% RRF   │
                              │  Rank 4-10: 60% RRF   │
                              │  Rank 11+:  40% RRF   │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │   Final Results       │
                              └───────────────────────┘
```

---

## Design Decisions & Tradeoffs

### 1. Strong Signal Detection (Skip Expansion)

**Decision**: Skip LLM query expansion when BM25 returns a strong, clear match.

```typescript
// src/qmd.ts:2108-2110
const topScore = initialFts[0]?.score ?? 0;
const secondScore = initialFts[1]?.score ?? 0;
const hasStrongSignal = topScore >= 0.85 && (topScore - secondScore) >= 0.15;
```

**Why?**
- **Latency**: Query expansion adds 500ms-2s of LLM inference
- **Precision**: If BM25 already has an exact match, expansion often adds noise
- **Cost**: Even local LLMs use compute

**Tradeoff**: May miss relevant documents if the query happens to match irrelevant text strongly.

### 2. Token-Based Chunking (800 tokens, 15% overlap)

**Decision**: Chunk documents by actual token count, not characters.

```typescript
// src/store.ts:52-57
export const CHUNK_SIZE_TOKENS = 800;
export const CHUNK_OVERLAP_TOKENS = Math.floor(CHUNK_SIZE_TOKENS * 0.15);  // 120 tokens
```

**Why 800 tokens?**
- Embedding model context windows are ~512-2048 tokens
- 800 balances semantic coherence vs. granularity
- Larger chunks = more context but less precise retrieval
- Smaller chunks = more precise but lose context

**Why 15% overlap?**
- Prevents information loss at chunk boundaries
- If a key sentence spans chunks, overlap ensures both chunks are findable

**Tradeoff**: More chunks = more storage, slower embedding, more vectors to search.

### 3. Two-Step Vector Query (No JOINs with sqlite-vec)

**Decision**: Query sqlite-vec separately, then JOIN results in a second query.

```typescript
// src/store.ts:1912-1927
// Step 1: Get vector matches (no JOINs!)
const vecResults = db.prepare(`
  SELECT hash_seq, distance
  FROM vectors_vec
  WHERE embedding MATCH ? AND k = ?
`).all(embedding, limit * 3);

// Step 2: Separate query for document data
const docRows = db.prepare(`
  SELECT ... FROM content_vectors cv
  JOIN documents d ON d.hash = cv.hash
  WHERE cv.hash || '_' || cv.seq IN (${placeholders})
`).all(...hashSeqs);
```

**Why?** sqlite-vec virtual tables hang indefinitely when combined with JOINs in the same query. This is a known limitation.

**Tradeoff**: Two queries instead of one, slightly more latency.

### 4. Position-Aware Score Blending

**Decision**: Trust retrieval more for top results, trust reranker more for lower results.

```typescript
// src/qmd.ts:2247-2259
if (rrfRank <= 3) {
  rrfWeight = 0.75;  // Trust retrieval for exact matches
} else if (rrfRank <= 10) {
  rrfWeight = 0.60;
} else {
  rrfWeight = 0.40;  // Trust reranker for lower-ranked
}
const blendedScore = rrfWeight * rrfScore + (1 - rrfWeight) * rerankScore;
```

**Why?**
- Top BM25 results are often exact matches - reranker might rank them lower
- Lower retrieval results benefit more from semantic understanding
- Prevents reranker from completely overriding good keyword matches

**Tradeoff**: Complex to tune, may not be optimal for all query types.

### 5. Content-Addressable Storage

**Decision**: Store content by hash, reference from documents.

```
documents.hash → content.hash → content.doc
```

**Why?**
- **Deduplication**: Same content in multiple files stored once
- **Efficient change detection**: Hash comparison, not content diff
- **Embedding reuse**: If content hasn't changed, embeddings are still valid

**Tradeoff**: Extra JOIN for every content lookup.

### 6. Local LLM with Session Management

**Decision**: Use `node-llama-cpp` with explicit session lifecycle.

```typescript
// src/llm.ts:1153-1165
export async function withLLMSession<T>(
  fn: (session: ILLMSession) => Promise<T>,
  options?: LLMSessionOptions
): Promise<T> {
  const manager = getSessionManager();
  const session = new LLMSession(manager, options);
  try {
    return await fn(session);
  } finally {
    session.release();
  }
}
```

**Why?**
- Prevents model disposal during active operations
- Coordinates idle timeout with active sessions
- Clean resource cleanup on errors

**Tradeoff**: More complex than direct API calls.

### 7. YAML Configuration (Not Database)

**Decision**: Store collection config in `~/.config/qmd/index.yml`, not SQLite.

```yaml
collections:
  notes:
    path: /home/user/notes
    pattern: "**/*.md"
    context:
      "/": "Personal notes and journal entries"
      "/work": "Work-related documentation"
```

**Why?**
- Human-readable, editable
- Version control friendly
- Easy to backup/share
- Clear separation: YAML = config, SQLite = data

**Tradeoff**: Two sources of truth (YAML + database must stay in sync).

### 8. Reciprocal Rank Fusion (RRF) for Merging

**Decision**: Use RRF with k=60 to combine multiple ranked lists.

```typescript
// src/store.ts:2118-2161
const rrfContribution = weight / (k + rank + 1);
// Plus top-rank bonuses
if (topRank === 0) rrfScore += 0.05;
else if (topRank <= 2) rrfScore += 0.02;
```

**Why RRF over other fusion methods?**
- **Score-agnostic**: Works regardless of how different systems score
- **Rank-based**: Only cares about position, not absolute scores
- **Simple**: No learned weights needed
- **Proven**: Well-established in information retrieval

**Why k=60?** Standard value that works well empirically. Lower k = more aggressive (top ranks dominate), higher k = more democratic.

---

## Key Algorithms

### BM25 Score Normalization

```typescript
// Raw BM25: negative, lower is better (-10 strong, -2 weak)
// Normalized: positive, higher is better (0.91 strong, 0.33 weak)
const score = 1 / (1 + Math.abs(bm25_score));
```

### Document Chunking

```typescript
// src/store.ts:1166-1241
function chunkDocument(content, maxChars, overlapChars) {
  // Find natural break points in priority order:
  // 1. Paragraph break (\n\n)
  // 2. Sentence end (. ! ?)
  // 3. Line break (\n)
  // 4. Word boundary (space)

  // Look in last 30% of chunk for break point
  const searchStart = Math.floor(slice.length * 0.7);
}
```

### Query Expansion (Structured Output)

```typescript
// src/llm.ts:801-872
// Uses constrained grammar for structured output
const grammar = await llama.createGrammar({
  grammar: `
    root ::= line+
    line ::= type ": " content "\\n"
    type ::= "lex" | "vec" | "hyde"
    content ::= [^\\n]+
  `
});

// Generates queries like:
// lex: specific keywords
// vec: semantic paraphrase
// hyde: hypothetical document that would answer this
```

---

## Extension Points

### Adding a New Search Backend

1. Add new search function in `store.ts`:
```typescript
export function searchNewBackend(db: Database, query: string, limit: number): SearchResult[]
```

2. Add to RRF fusion in `qmd.ts`:
```typescript
const newResults = searchNewBackend(db, query, 20);
rankedLists.push(newResults.map(r => ({ file: r.filepath, ... })));
```

### Adding a New Model

1. Update model URIs in `llm.ts`:
```typescript
const DEFAULT_EMBED_MODEL = "hf:your/model/path.gguf";
```

2. Adjust embedding dimensions in `store.ts`:
```typescript
ensureVecTable(db, 1024);  // For 1024-dim embeddings
```

### Adding a New Output Format

1. Add to `formatter.ts`:
```typescript
export function formatAsYAML(results: SearchResult[]): string { ... }
```

2. Add CLI flag in `qmd.ts`:
```typescript
yaml: { type: "boolean" },
// ...
else if (values.yaml) format = "yaml";
```

### Adding a New Command

1. Add to CLI router in `qmd.ts`:
```typescript
case "mycommand":
  await myCommandHandler(args, opts);
  break;
```

2. Implement handler:
```typescript
async function myCommandHandler(args: string[], opts: OutputOptions): Promise<void> {
  const db = getDb();
  // ... implementation
  closeDb();
}
```

---

## Performance Characteristics

| Operation | Typical Latency | Bottleneck |
|-----------|-----------------|------------|
| BM25 search | 5-20ms | SQLite FTS5 |
| Vector search | 50-200ms | sqlite-vec + embedding |
| Query expansion | 500ms-2s | LLM inference |
| Reranking (40 docs) | 2-5s | Cross-encoder inference |
| Full hybrid query | 3-8s | LLM operations |

### Memory Usage

- SQLite: ~100MB for 10K documents
- Embedding model: ~600MB (embeddinggemma-300M Q8)
- Reranker model: ~1.2GB (Qwen3-Reranker-0.6B Q8)
- Query expansion model: ~1.5GB (qmd-query-expansion-1.7B Q4)

---

## Summary: Why QMD Works

1. **Hybrid > Either Alone**: BM25 handles exact matches, vectors handle semantics
2. **Local = Control**: No API costs, no data leaving your machine, works offline
3. **Simple Stack**: SQLite + local GGUF models, no infrastructure
4. **Smart Defaults**: Strong signal detection, position-aware blending, chunk selection

When forking, the most impactful areas to customize:
- Chunking strategy (size, overlap, break points)
- Score blending weights
- Strong signal threshold
- Model selection

Good luck with your RAG journey!
