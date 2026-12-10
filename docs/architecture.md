# Architecture

## Stages

```mermaid
flowchart LR
    subgraph Sources
        CSV[companies.csv]
        PQ[prices.parquet]
        XL[fundamentals.xlsx]
        DOCS[documents/*.md, *.txt, *.pdf]
    end
    CSV & PQ & XL & DOCS --> ING[Ingest<br/>read + SHA-256]
    ING --> TR[Transform<br/>schema, types, dedup,<br/>entity resolution, text cleaning]
    TR --> DQ[Quality gate<br/>YAML rules]
    DQ -->|failing rows| Q[(quarantine/*.parquet)]
    DQ -->|report| R[quality_report.json / .md / .html]
    DQ -->|critical breach| STOP([run = failed_quality<br/>nothing published])
    DQ -->|clean rows| CUR[(curated/*.parquet)]
    CUR --> CH[Chunk + metadata<br/>+ fundamentals to text]
    CH --> EMB[Embedder<br/>hashing / ST / OpenAI]
    EMB --> VS[(Vector store<br/>SQLite or pgvector)]
    VS --> API[FastAPI<br/>/search /ask]
    ING & TR & DQ & EMB -.-> META[(metadata.db<br/>runs, sources, rules)]
    META --> API2[FastAPI<br/>/runs /quality /metrics]
```

| Module | Responsibility |
|---|---|
| `aidp.config` | Pydantic models for `config/pipeline.yaml`; config fingerprint recorded per run |
| `aidp.ingest` | CSV / Excel / Parquet readers, document loader (front matter or file-name metadata, optional PDF), file hashing |
| `aidp.transform` | snake_case + alias mapping, type coercion with failure counts, exact de-dup, `EntityResolver` |
| `aidp.text` | Text cleaning and sentence-aware chunking with overlap |
| `aidp.quality` | Rule models, rule evaluation, quarantine split |
| `aidp.report` | JSON / Markdown / HTML validation reports |
| `aidp.embeddings` | `Embedder` protocol; `HashingEmbedder` (default), sentence-transformers, OpenAI-compatible |
| `aidp.vectorstore` | `VectorStore` protocol; `SQLiteVectorStore` (default), `PgVectorStore` |
| `aidp.lineage` | `MetadataStore`: runs, source files, per-dataset counts, rule results |
| `aidp.pipeline` | Orchestration and the quality gate |
| `aidp.rag` | `RAGService`, `ExtractiveAnswerer` (default), OpenAI-compatible answerer |
| `aidp.api` / `aidp.cli` | FastAPI service and Typer CLI |

## Processing order and entity resolution

`companies` is the entity master. It is ingested and validated first, and only its clean rows
build the `EntityResolver`. Every downstream dataset is mapped to a canonical `company_id`
using the identifiers it has, tried in the order set in config (`resolve_entity`):

1. exact identifier match (ticker, ISIN, LEI), after trimming and upper-casing
2. exact match on the normalised name (lower case, no punctuation, legal suffixes such as
   *Inc*, *plc*, *Ltd* and *Corporation* removed)
3. fuzzy name match (`difflib` ratio >= 0.88)

The method used (`ticker`, `isin`, `name_exact`, `name_fuzzy` or unresolved) is stored in an
`entity_match` column and counted per run in lineage. Unresolved rows fail the
`referential` rule and go to quarantine. A company that fails its own checks (for example an
invalid LEI) is left out of the master, so its prices and documents are quarantined too:
nothing about an unvalidated entity reaches the index.

## Chunking and embedding

- Documents are cleaned (NFKC, HTML entities and tags, typographic quotes, page furniture and
  boilerplate removed by configurable regexes) and split into sentences. Headings become their
  own sentences.
- Sentences are packed into chunks of at most `chunk_size` words. The last whole sentences of a
  chunk, up to `overlap` words, are repeated at the start of the next one.
- Structured fundamentals are turned into one narrative document per company ("In Q2 FY2026,
  X reported revenue of USD ... million ..."), so numeric questions use the same retriever.
- The embedded text gets a short header (company, ticker, sector, document type and title),
  because a short chunk on its own often does not say which company it is about. The stored
  and returned text stays the raw chunk.
- Chunk IDs are content hashes, and a re-run replaces chunks per `doc_id`, so runs are
  idempotent.
- Every vector is stored with its embedding `model_version`, and search only compares vectors
  from the same version. If the configured model changes, the index is rebuilt rather than
  mixing vector spaces.

## Lineage model (`artifacts/metadata.db`)

| Table | Contents |
|---|---|
| `runs` | run_id, mode (`run`/`validate`), status (`running`, `success`, `failed_quality`, `error`), timestamps, config hash, embedding provider/version/dim, chunking params, rows in/out/quarantined, chunks indexed, report path, error |
| `run_sources` | every input file with its dataset, SHA-256, size and row count |
| `run_datasets` | per dataset: rows in, exact duplicates dropped, type-coercion failures, entity-match counts, rows out, rows quarantined |
| `rule_results` | every rule evaluated: severity, failed/total, failure rate, threshold, pass/fail, message |

A copy of the run record is also written to `artifacts/runs/<run_id>/run.json`, next to the
quality reports and quarantine files.

## Output layout

```
artifacts/
  metadata.db                 lineage (SQLite)
  vectors.db                  default vector store (SQLite)
  curated/<dataset>.parquet   latest published clean data (only written by successful runs)
  runs/<run_id>/
    quality_report.{json,md,html}
    quarantine/<dataset>.parquet   failing rows + _failed_rules column
    run.json
```

## Swapping components

- **Embeddings:** set `embedding.provider` to `sentence-transformers` (`pip install '.[st]'`)
  or `openai` (any OpenAI-compatible `/embeddings` endpoint; `OPENAI_API_KEY`,
  optional `base_url`).
- **Vector store:** set `vector_store.provider: pgvector` and a `dsn`
  (`pip install '.[pgvector]'`). `docker compose --profile pgvector up` starts Postgres with
  pgvector and an app container using `config/pipeline.pgvector.yaml`.
- **Answer generation:** set `llm.provider: openai` to use an OpenAI-compatible
  chat-completions endpoint. The prompt only allows answers from the numbered context passages,
  with `[n]` citations.
