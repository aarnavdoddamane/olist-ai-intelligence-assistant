# Olist AI Intelligence Assistant

**Current application:** Olist Intelligence Workspace V1.0.0-rc1 (local Streamlit release candidate) with the V0.9.4 MCP agent - Direct Evidence Planning and Intelligent Caching

**Retrieval engines:** Keyword retrieval V0.5; semantic retrieval V0.1; experimental hybrid retrieval V0.1; reformulation V0.2 with process-local LRU; persistent embedding cache format V1

**SQL components:** Read-only schema inspector V0.1; restricted SQL engine V0.1; Text-to-SQL V0.1.1

**MCP integration:** Local four-tool baseline (V0.9); advanced five-tool server V0.3.4 with the V0.9.4 agent; Python MCP SDK 2.4.1 (observed local environment)

**Evaluation:** V0.2.6 deterministic regression (111/111 passed); V0.1 actual-reference evidence (12/12 previously passed during reliability work); V0.3 selective live evaluation (2/2 targeted V0.9.4 cases passed). Retrieval benchmark V0.3: 0.257 s observed exact-repeat search with both caches hit, not end-to-end agent latency. All five live cases have passing latest observed outcomes across successive versions, not a full five-case V0.9.4 rerun or an overall accuracy estimate. The Day 11 candidate passed 14 workspace, 111 backend and 12 reference checks (137/137 total).

**Development status:** Local, read-only portfolio release candidate; not a production or publicly deployed service.

## Quick Start: Graphical Workspace

With the authorized reference data in the documented directory structure,
the tested Python environment activated, and Ollama running:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. The two workspace views are **Business overview**
and **AI assistant**. Check generated SQL, citations and source records
before relying on results. Stop the local application with Ctrl+C.
The separately runnable CLI agent remains available.

## Project Overview

The Olist AI Intelligence Assistant is a locally hosted AI-powered
business intelligence application designed to analyse historical
e-commerce delivery performance and seller risk.

The project extends an existing Business Intelligence 2 (BI2)
academic project by incorporating Python, local Large Language
Models (LLMs), conversational AI, analytical tool calling,
Retrieval-Augmented Generation (RAG), local text embeddings, semantic
search, model-assisted query reformulation, controlled multi-step
agent workflows, restricted natural-language-to-SQL analytics and
local Model Context Protocol (MCP) integration. The graphical workspace
adds a local Streamlit interface with evidence panels, visual analytics
and session-scoped MCP reuse.

The objective is to transform verified business data into
accessible, actionable management insights through natural-language
interaction.

## Business Problem

E-commerce businesses need to monitor seller delivery performance,
identify potential operational risks and prioritise management
attention.

Traditional dashboards provide structured performance indicators,
but users must manually investigate and interpret the information.

This project explores how AI can complement conventional business
intelligence by enabling users to ask business questions, retrieve
verified analytical results and receive management recommendations.

## Project Objectives

- Combine conventional business intelligence with AI.
- Analyse historical seller delivery performance.
- Generate automated management summaries.
- Enable natural-language interaction with business data.
- Retrieve seller-level analytical information dynamically.
- Implement conversational memory.
- Develop controlled AI agent capabilities.
- Retrieve relevant business definitions and methodology from documentation.
- Ground responses in structured data and retrieved documentation.
- Evaluate retrieval behaviour through automated regression tests.
- Compare lexical, semantic and hybrid retrieval against the same source-retrieval benchmark.
- Improve retrieval of business-language paraphrases through context-preserving query reformulation.
- Generate and execute restricted read-only SQL from natural-language questions.
- Combine executed database results with documented KPI definitions.
- Expose existing analytical capabilities through a standard local MCP client/server interface.
- Separate compound business requests and validate targeted SQL scope requirements.
- Measure local retrieval latency, safely reuse document embeddings and successful exact-input query rewrites, and avoid unnecessary host planning calls.
- Provide a browser-based local business workspace while preserving read-only data access and evidence inspection.
- Reduce unsupported AI-generated conclusions.
- Establish a foundation for enterprise AI applications.

## Dataset

The project uses processed seller delivery performance data
derived from the Brazilian E-Commerce Public Dataset by Olist.

The seller analytics tools use the following processed CSV file:

`bi2_seller_delivery_performance.csv`

This file was generated through the existing academic BI2
data-processing workflow.

The AI application accesses a separate reference copy of the
processed dataset, rather than modifying the original BI2 project.

The processed dataset is not included in this repository.
An authorised copy of the BI2 export is required to reproduce
the current prototype.

The RAG knowledge base also reads two local reference documents:

- `BI2_KPI_Dictionary.csv` - KPI definitions, business rules, calculation methodology, documented baselines and limitations.
- `README_setup.txt` - setup documentation and recorded analytical limitations.

Neither document is included in this repository. The reference
folder is read-only from the application's perspective. Its
documentation reflects the copied project revision and is not
a live connection to Power BI, KNIME or the original submission.

The Text-to-SQL components additionally access a separate reference
copy of the historical SQLite database, `Olist_BI2_Database.db`.
The schema inspector discovered nine tables and 52 columns. Eight
tables are approved for limited analytical querying; geolocation
and selected sensitive or free-text fields are excluded. Most columns
have no declared type and no foreign keys are declared. Business
relationships and aggregation grain therefore require independent
validation. This database is not included in the repository.

Data reuse and redistribution remain subject to the applicable
dataset permissions and university coursework requirements.
The repository is source code only; obtain appropriate permission
for any data, documentation or derived outputs used or shared.
Attribution to Olist is retained.

## Verified Business Metrics

The current reference dataset contains:

| Metric | Value |
|---|---:|
| Total sellers | 3,095 |
| Assessable sellers | 627 |
| High-risk sellers | 77 |
| Moderate-risk sellers | 118 |
| Low-risk sellers | 432 |
| Sellers with insufficient data | 2,468 |
| Insufficient-data share of all sellers | 79.74% |
| High-risk share of assessable sellers | 12.28% |
| Moderate-risk share of assessable sellers | 18.82% |
| Low-risk share of assessable sellers | 68.90% |

These metrics describe the current historical reference dataset.
The Python application calculates the metrics from the input file
rather than hardcoding their values. These are counts of the
existing exported risk labels; Python does not independently
recompute the classifications from raw order records.

## Business Classification Rules

| Risk classification | Business rule |
|---|---|
| Insufficient data | Fewer than 30 eligible seller-order associations |
| Low risk | At least 30 eligible associations and late delivery rate below 8% |
| Moderate risk | At least 30 eligible associations and late delivery rate from 8% to below 12% |
| High risk | At least 30 eligible associations and late delivery rate of 12% or higher |

The classifications are inherited from the existing BI2
analytical workflow.

Risk classifications describe historical delivery performance.
They do not establish seller responsibility for delivery delays
or guarantee future performance.

Insufficient data indicates that the minimum sample-size
requirement has not been met. It does not necessarily indicate
missing records or poor seller performance.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development and data analysis |
| Python CSV module | Reading structured data and KPI documentation with explicit CSV quoting |
| Python standard library (math, re, io) | Text normalization, relevance scoring and CSV parsing |
| Pathlib | Managing local file paths |
| SQLite and Python sqlite3 | Read-only relational schema inspection, SQL authorization and query execution |
| Requests | Communicating with the local AI API |
| JSON | Structured data exchange |
| Ollama | Running the AI model locally |
| Qwen3 | Natural-language understanding, planning, query reformulation and AI responses |
| Nomic Embed Text v1.5 | Local 768-dimensional text embeddings |
| Cosine similarity | Ranking document embeddings by similarity to a query |
| Reciprocal Rank Fusion (RRF) | Experimental fusion of lexical and semantic rankings |
| Model Context Protocol (MCP) Python SDK | Local stdio server, tool discovery and structured tool invocation |
| Pydantic | Typed tool argument constraints and validation |
| asyncio | Asynchronous MCP client orchestration |
| Streamlit 1.69.0 | Local browser dashboard, chat interface and per-browser session state |
| Altair 6.4.0 | Color-coded risk charts and guarded SQL category/count visualization |
| threading, queue and concurrent.futures | Session-scoped MCP transport lifecycle and serialized requests |
| Git | Local version control |
| GitHub | Source-code repository and portfolio |
| Visual Studio Code | Development environment |

## Local AI Models

The application currently uses:

`qwen3:4b-instruct-2507-q4_K_M`

The model runs locally through Ollama.

The Python application communicates with the model using
the local API endpoint:

`http://localhost:11434/api/chat`

The advanced retrieval pipeline also uses `nomic-embed-text:v1.5`
through `http://127.0.0.1:11434/api/embed`. The embedding model
produces 768-dimensional vectors. The document and query inputs use
`search_document:` and `search_query:` task prefixes respectively.
The implementation requests a 2,048-token embedding context and
rejects implicit truncation. Document embeddings are built in memory
from the same validated local passages; no vector database or
external embedding service is required.

The current implementation does not require a paid external
AI API or a cloud-hosted language model.

## Backend System Architecture (Version 0.9.4)

```mermaid
flowchart TD
    U[Business question] --> A{Recognized direct evidence plan?}
    A -->|Yes| P[Deterministic tool selection]
    A -->|No| LLM[Local Qwen planning]
    P --> C[MCP client]
    LLM --> C
    C <-->|Local stdio| M[Advanced MCP server]
    M --> O[Order summary]
    M --> S[Seller summary and ranking]
    M --> R[Advanced RAG]
    M --> Q[Focused Text-to-SQL]
    O --> D[(Read-only SQLite reference)]
    S --> F[Processed seller CSV]
    R --> K[KPI dictionary and setup documentation]
    R --> X[Validated persistent and memory embedding index]
    R --> W[Exact-input memory rewrite cache]
    Q --> V[Targeted scope validation and restricted execution]
    V --> D
    C --> E[Current-turn evidence register]
    E --> G{Complete supported structured request?}
    G -->|Yes| J[Deterministic evidence composition or SQL fast path]
    G -->|No| L[Grounded Qwen synthesis]
    J --> H[Current-turn citation validation]
    L --> H
    H --> I[Validated response or marked evidence fallback]
```

MCP is the transport and tool-discovery layer, not a replacement for
the language model, RAG, SQL engine, business rules or evidence
validation. The agent starts a separate local Python server process
using the current virtual environment's interpreter and discovers
the server's structured tool schemas. The server communicates over
standard input/output (stdio); diagnostic output is kept separate
from the protocol stream. No remote MCP deployment or external
business-system connection is configured.

The basic MCP client independently exercises four tools before using
a model to plan calls. The advanced agent exposes five approved tools:

| Tool | Purpose and evidence source |
|---|---|
| get_order_summary | Distinct historical order and delivered-order counts from restricted SQLite |
| get_seller_summary | Aggregate historical seller-risk classifications from the reference export |
| get_top_sellers | Validated seller ranking by eligible seller-order association count |
| search_knowledge | Ranked documentary evidence; advanced local semantic and keyword retrieval, with keyword fallback identified as such |
| query_database | Focused natural-language SQL planning and restricted read-only execution |

The advanced MCP host preserves the original user question but passes
a focused SQL subquestion to the SQL planner for mixed requests.
Required evidence categories are evaluated per separable request
clause. Narrow, recognized self-contained requests with empty
history can use a deterministic first-round plan. The model
otherwise proposes tools and arguments dynamically and can
continue planning when required evidence is missing. Routing
and validation are safeguards, not hardcoded question-to-answer
mappings. The server rejects unrequested
timestamp references for recognized delivered-status-only count and
ranking questions, allowing at most one scope repair. Explicit
calendar-date delivery calculations retain the existing Text-to-SQL
calendar-date contract. Neither targeted guard proves SQL semantics.

The advanced agent uses up to three planning rounds, four distinct
tool calls and two database-tool calls per question (the SQL scope
repair can require another model generation inside a database-tool
call). It retains two recent conversation turns and limits each
question to 500 characters. The advanced MCP index is obtained
lazily on the first document search from a validated disk cache
or fresh build; subsequent searches revalidate current identity
and may use memory. Query rewrites use an exact-input LRU cache. Evidence labels such as E1 and E2
identify MCP tool results; each retrieved document can also be
identified by its filename and record/line location. Citation
validation checks label existence, exact referenced locations where
supplied, and required evidence coverage, not unrestricted
claim-level factual entailment. Each requested ranking result must
be cited. Unsupported or rejected SQL plans do not become executed
database evidence. The server checks recognized unavailable company
financial measures against the approved schema before generating
or executing SQL.

The document selection step prioritizes uniquely matched catalogue
titles and follows explicit numerator, denominator and eligible
population references within the validated passage budget.
For selected complete factual requests, the host assembles an
answer directly from current-turn evidence instead of invoking the
LLM again. Scope, data shape, dependencies and citations must pass
the applicable renderer's checks. Unsupported wording, ambiguous
or incomplete evidence and broader interpretation requests do not
qualify for those structured composition paths.

The V0.8, V0.9 and earlier agents remain runnable as separate
development baselines.

### Earlier integrated SQL architecture (Version 0.8)

```text
Natural-language question + recent conversational context
                         |
                  Local Qwen planner
                         |
          Tool allowlist and evidence requirements
             /             |               \
            v              v                v
    get_top_sellers   search_knowledge   query_database
     Seller CSV       Lazy local index   Focused SQL question
         |            Advanced RAG         |
         |                |           Schema-aware SQL plan
         |                |           Targeted calendar-date checks
         |                |           Restricted read-only execution
         v                v                 v
        [T]              [S]               [Q]
             \            |              /
               Current-turn evidence register
                         + [DATA] seller metrics
                           |
                   SQL-only fast path OR
                  Grounded model synthesis
                           |
                 Structural citation checks
                           |
                    Answer with evidence
```

The V0.8 agent retains the earlier seller analytics and document
retrieval modules. It adds a natural-language database tool whose
SQL is generated using an approved schema catalogue and executed
through a separate restricted engine. The model cannot directly
execute arbitrary database commands. The original question is
preserved alongside the focused SQL subquestion where length permits.

For a simple database-only request, the agent can display the actual
SQL result directly without a further answer-generation model call.
For mixed questions, the answer can combine SQL evidence (`Q1`),
document passages (`S1`), seller-tool results (`T1`) and aggregate
seller metrics (`DATA`). The local semantic index is built on the first
document search, not on application startup. Conversation history is
temporary. Planning is limited to four rounds, four distinct tool
calls and two SQL calls per question. Tool-category checks and citation
checks do not establish that every requested calculation or claim is
correct.

### Earlier advanced architecture (Version 0.7.1)

```text
Business question + recent conversational context
                         |
                         v
              Local Qwen tool planning
                         |
                         v
          Python tool allowlist and evidence requirements
                  /                         \
                 v                           v
           get_top_sellers             search_knowledge
         Read-only seller CSV          Original + focused query
                 |                           |
                 |                           v
                 |                KPI catalogue-guided rewrite
                 |                           |
                 |                  Lexical + semantic search
                 |                           |
                 |               Rank interleaving and deduplication
                 |                  Exact measure dependencies
                 v                           v
              Current-turn evidence register (DATA, T, S)
                         |
                         v
             Separate grounded answer generation
                         |
                         v
              Structural evidence-reference checks
                         |
                         v
                   Answer with citations
```

The semantic index is built once per process from the approved local
knowledge documents. The advanced agent preserves the original user
question when asking the language model to reformulate a search query.
It considers semantic results for the original, reformulated and
planner-focused queries, alongside keyword results for the reformulated
query. It interleaves ranked candidates, removes duplicates by source
and location, and can retrieve a referenced KPI measure by exact title
from a documented numerator or denominator field. Up to three passages
are returned for an advanced knowledge search. Rewrites and semantic
query results are reused within the current turn.

The experimental equal-weight RRF module is not the default advanced
agent retrieval strategy: its initial benchmark did not improve on
semantic-only retrieval. A valid citation is still not proof of claim
accuracy or completeness. Multi-topic evidence coverage remains a
known limitation (see evaluation results below).

### Earlier integrated architecture (Version 0.6.1)

```text
Business question + recent conversational context
                       |
                       v
              AI tool planning (Qwen / Ollama)
                       |
                       v
         Python evidence requirements and tool allowlist
                /                              \
               v                                v
        get_top_sellers                  search_knowledge
        Read-only seller CSV             Local KPI dictionary + README
              |                                |
              v                                v
        Ranked seller records            Relevant document passages
                \                              /
                 v                            v
                    Current-turn evidence register
                 (aggregate metrics + tools + sources)
                               |
                               v
                     Separate AI answer generation
                               |
                               v
                   Evidence-reference validation
                               |
                               v
                     Business answer with citations
```

The model proposes tool selections, search queries and parameters.
Python executes only approved functions, validates their arguments
and applies bounded execution. Evidence requirements use general
keyword-based rules for selected categories of questions; these are
routing safeguards rather than hardcoded business answers.

The answer-generation stage receives the evidence collected for
the current question. It does not have tool access. This separates
deterministic data calculations and retrieval from probabilistic
AI interpretation. The application cannot guarantee that the model
selects every relevant tool or interprets every retrieved fact correctly.

## Repository Structure

```text
olist-ai-intelligence-assistant/
|
|-- inspect_data.py
|-- ai_summary.py
|-- seller_analytics.py
|-- ask_olist.py
|-- seller_tools.py
|-- ask_olist_tools.py
|-- ask_olist_agent.py
|-- knowledge_retrieval.py
|-- ask_olist_rag.py
|-- ask_olist_agent_rag.py
|-- evaluate_retrieval.py
|-- semantic_retrieval.py
|-- evaluate_search_methods.py
|-- hybrid_retrieval.py
|-- query_reformulation.py
|-- embedding_cache.py
|-- benchmark_performance.py
|-- ask_olist_agent_advanced.py
|-- database_schema.py
|-- sql_query_engine.py
|-- text_to_sql.py
|-- ask_olist_agent_sql.py
|-- olist_mcp_server.py
|-- olist_mcp_client.py
|-- ask_olist_agent_mcp.py
|-- olist_mcp_server_advanced.py
|-- ask_olist_agent_mcp_advanced.py
|-- evaluate_mcp_agent.py
|-- evaluate_reference_evidence.py
|-- evaluate_live_agent.py
|-- streamlit_app.py
|-- streamlit_mcp_bridge.py
|-- evaluate_streamlit_bridge.py
|-- .streamlit/
|   |-- config.toml
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Application Modules

| File | Purpose |
|---|---|
| inspect_data.py | Inspects the dataset and calculates business metrics |
| ai_summary.py | Generates automated AI management summaries |
| seller_analytics.py | Provides reusable seller analytics functions |
| ask_olist.py | Provides interactive AI question answering and conversational memory |
| seller_tools.py | Provides validated seller-level analytical functions |
| ask_olist_tools.py | Implements native single-step AI tool calling |
| ask_olist_agent.py | Implements the earlier controlled multi-step AI agent loop |
| knowledge_retrieval.py | Loads, validates, chunks and ranks local knowledge passages |
| ask_olist_rag.py | Implements the standalone evidence-grounded RAG prototype |
| ask_olist_agent_rag.py | Implements integrated RAG and seller tools with separate planning and answer generation |
| evaluate_retrieval.py | Runs eight deterministic source-retrieval regression tests |
| semantic_retrieval.py | Builds an in-memory local embedding index and ranks passages by cosine similarity |
| evaluate_search_methods.py | Compares keyword and semantic retrieval on 11 answerable questions plus two unsupported diagnostics |
| hybrid_retrieval.py | Implements experimental RRF and a three-method retrieval comparison |
| query_reformulation.py | V0.2 local query rewriting with dynamic KPI catalogue and bounded exact-input memory LRU |
| embedding_cache.py | Validated optional persistent JSON document-vector index, identity checks and memory reuse |
| benchmark_performance.py | V0.3 isolated retrieval-stage timing, cache status, rewrite-call counting and evidence comparison |
| ask_olist_agent_advanced.py | Implements V0.7.1 advanced multi-tool RAG using earlier agent utilities and the new retrieval modules |
| database_schema.py | Discovers relational schema metadata from the read-only reference database |
| sql_query_engine.py | Enforces approved tables, columns, SQL operations, functions and query resource limits |
| text_to_sql.py | Generates structured SQL plans from natural language and checks targeted calendar-date requirements |
| ask_olist_agent_sql.py | Integrates restricted Text-to-SQL, seller analytics and advanced RAG (V0.8) |
| olist_mcp_server.py | Local four-tool MCP server using existing read-only analytics and lexical retrieval |
| olist_mcp_client.py | Independent MCP discovery, invocation and argument-validation smoke tests |
| ask_olist_agent_mcp.py | V0.9 model-driven four-tool MCP agent |
| olist_mcp_server_advanced.py | V0.3.4 five-tool MCP server with persistent embedding reuse, current catalogue validation, named KPI dependencies, schema capability checks, focused Text-to-SQL and scoped validation |
| ask_olist_agent_mcp_advanced.py | V0.9.4 orchestration, conservative direct first-round planning, per-clause routing, bounded tool calls, citation checks, structured factual composition and explicitly marked partial-evidence fallback |
| evaluate_mcp_agent.py | V0.2.6 deterministic regression suite (111 tests) for routing, cache handling, evidence composition and earlier reliability safeguards using controlled fixtures and mocks |
| evaluate_reference_evidence.py | V0.1 checks actual read-only SQLite values, seller exports, KPI definitions and selected keyword retrieval |
| evaluate_live_agent.py | V0.3 selectable live evaluation with evidence, citation and unsupported-data checks, plus host planning and synthesis call counts; actual MCP, Ollama and authorized reference data |
| streamlit_app.py | Local business overview, AI chat, evidence/SQL inspection, timing, chart population selector and guarded visualizations |
| streamlit_mcp_bridge.py | Browser-session-owned MCP worker, serialized operations, idle disconnect and existing V0.9.4 host integration |
| evaluate_streamlit_bridge.py | 14 defined deterministic lifecycle, currency, chart and prompt-budget checks |
| .streamlit/config.toml | Local-only address, disabled usage statistics and visual theme |
| requirements.txt | Records Python dependencies |
| .gitignore | Excludes unnecessary and sensitive local files from Git tracking |
| README.md | Documents the project |

## Implemented Capabilities

### Automated Business Analytics

The Python application reads the processed seller delivery
performance dataset and calculates:

- Total seller count
- Assessable seller count
- Seller risk category distribution
- Insufficient-data percentage
- Risk category percentages among assessable sellers

### Automated AI Reporting

The AI generates structured management reports containing:

- Executive summaries
- Key business insights
- Recommended management actions
- Important data limitations

### Interactive Question Answering

Users can enter natural-language business questions
and receive responses based on verified business metrics.

### Conversational Memory

The application retains recent conversation exchanges,
allowing the AI to understand follow-up questions.

This memory is temporary and resets when the application
is closed.

### Native AI Tool Calling

The AI model can dynamically request the execution of
an approved Python analytical function.

The original seller analytics tool is:

`get_top_sellers(risk_class, limit)`

The function retrieves seller IDs, risk classifications
and eligible seller-order association counts.

It supports the following categories:

- HIGH_RISK
- MODERATE_RISK
- LOW_RISK
- INSUFFICIENT_DATA

The requested number of results must be between 1 and 20.

Seller rankings are based on eligible order count,
not late delivery rate.

### Multi-step AI Agent

The earlier Version 0.4 agent demonstrated multiple analytical
operations for a single business question. Version 0.6.1 extends
this capability with a second, knowledge-retrieval tool.

The agent can:

1. Interpret the user request.
2. Select an available analytical tool.
3. Identify the required tool arguments.
4. Execute the approved Python function.
5. Receive verified analytical results.
6. Request additional analytical operations.
7. Generate a combined business response.

The current agent is deliberately restricted to approved
read-only analytical functionality.

The current integrated agent is limited to four distinct tool
executions and five planning rounds per question. Identical
repeated tool calls can reuse previously collected evidence.
Answer generation is separate and allows up to two attempts
when evidence-reference validation fails.

### Retrieval-Augmented Generation (RAG)

The retrieval engine searches local documentation dynamically:

1. Read approved reference files without modifying them.
2. Parse the KPI dictionary using explicit CSV quoting settings.
3. Validate each KPI record and retain its document location.
4. Represent each valid KPI record as an individual passage.
5. Split the README into overlapping ten-line chunks with a two-line overlap.
6. Normalize query terms and compute inverse-document-frequency weights.
7. Rank passages using body, title, definition and KPI-title phrase matches.
8. Return relevant passages with source names, record or line locations and relevance scores.

The current knowledge base contains 41 validated KPI records and
eight README passages, for a total of 49 searchable passages.
The standalone retrieval engine permits one to five results.
The integrated `search_knowledge` tool permits one to three.
This describes the earlier lexical retrieval engine, which remains
available and unchanged. The new semantic retrieval engine loads the
same validated passages and can be evaluated independently or used
by the advanced agent.

### Integrated knowledge and analytical tools

| Tool | Purpose | Scope |
|---|---|---|
| `get_top_sellers(risk_class, limit)` | Retrieve ranked seller-level records | Approved risk classes; 1-20 results |
| `search_knowledge(query, limit)` | Retrieve documented definitions, rules and limitations | Approved local documents; 1-3 passages; bounded query length |

The integrated agent can combine both tools for one question,
for example by retrieving ranked sellers and supporting
classification methodology. The agent can also answer aggregate
questions from the metrics calculated by Python.

### Evidence registers and citation checks

- `[DATA]` identifies the calculated aggregate metrics.
- `[T1]`, `[T2]` and subsequent tool identifiers identify seller-ranking results.
- `[S1]`, `[S2]` and subsequent source identifiers identify retrieved document passages.

The source register links document citations to filenames and
record or line locations. The answer validator checks whether
recognized citation identifiers refer to collected evidence and,
where applicable, whether required evidence categories are cited.
The system can retry generation when these checks fail.

Citation validation is structural, not a proof of factual
accuracy, completeness, semantic relevance or claim-level support.
Exact values and identifiers should still be checked against the
underlying records or verified tool output.

### Automated retrieval evaluation

The evaluation script executes an eight-case regression benchmark
against expected document names and positions in the local knowledge
base. It does not call the language model and is separate from
production retrieval. Expected references are test fixtures, not
hardcoded answers in the application.

| Evaluation measure | Latest observed local result |
|---|---:|
| Valid KPI records | 41 of 41 |
| Skipped KPI records | 0 |
| Searchable passages | 49 |
| Retrieval tests passed | 8 of 8 |
| Retrieval tests failed | 0 |
| Initial retrieval benchmark success rate | 100% |

The benchmark covers financial KPI retrieval, seller-risk thresholds,
denominator definitions, README lookup and KPI-title matching.
A pass means each expected source was present within the test's
retrieval limit. It does not measure overall AI answer accuracy,
retrieval precision, or generalisation to unseen questions.

Local manual end-to-end testing also demonstrated a seller-group
comparison requiring multiple tools, documented classification
thresholds, extraction of an exact documented numerical baseline
and abstention on an unsupported financial question. An earlier
response omitted a requested figure despite correct retrieval, and
other responses contained unsupported interpretations or required
citation retries. These are recognised limitations.

### Semantic retrieval and query reformulation

- The embedding module builds an in-memory index of all 49 validated passages in batches of eight.
- It validates embedding count, vector dimensions and finite values, then normalizes the vectors and ranks results using cosine similarity.
- The standalone semantic search accepts one to five passages and returns original text, source, location and similarity score.
- No embeddings are persisted in Git or a vector database.
- Query reformulation retrieves the available KPI catalogue dynamically from the local documentation. The language model proposes a focused search query, not an analytical answer.
- The advanced agent retains the original question alongside reformulated and planner-focused searches, reducing the risk of losing user intent. Exact documented measure dependencies can improve denominator coverage.

### Comparative retrieval evaluation

An expanded development benchmark contains 11 answerable questions
with manually specified expected sources and two unsupported questions
used for diagnostics. All methods use the same local knowledge base.
The expected source locations are evaluation fixtures, not runtime
question-to-answer rules. The two unsupported diagnostics are excluded
from the answerable-case metrics.

Definitions:

- **Hit@1:** Percentage of questions with at least one expected source ranked first.
- **Hit@3:** Percentage with at least one expected source in the top three.
- **Complete evidence@3:** Percentage with all expected sources in the top three.
- **MRR@3:** Mean reciprocal rank of the first expected source, or zero when absent from the top three.
- **Mean query latency:** Time per retrieval after any required index construction; excludes language-model answer generation.

Observed local three-method comparison:

| Metric | Keyword | Semantic | Hybrid (RRF) |
|---|---:|---:|---:|
| Hit@1 | 72.73% | 72.73% | 72.73% |
| Hit@3 | 72.73% | 90.91% | 72.73% |
| Complete evidence@3 | 8/11 (72.73%) | 10/11 (90.91%) | 8/11 (72.73%) |
| MRR@3 | 0.7273 | 0.8030 | 0.7273 |
| Mean query latency | 0.0104 s | 0.0549 s | 0.0654 s |

Semantic index construction took approximately 21.3 seconds in this
run, separate from per-query retrieval latency. The standalone
keyword-versus-semantic comparison produced the same source-coverage
results. Equal-weight RRF (constant 60, five candidates per method)
underperformed semantic retrieval on paraphrased questions in this
small evaluation, so hybrid retrieval is retained as an experiment.

These are observed retrieval results for a small, development-driven
benchmark, not held-out generalisation results or overall AI answer
accuracy. They do not measure end-to-end response latency or establish
that semantic retrieval is always superior. The earlier eight-case
regression benchmark is separate.

### Reformulation and advanced-agent validation

Targeted manual testing showed that the original semantic search
missed the documented total-payment KPI for a paraphrased customer
payment question. Catalogue-guided query reformulation retrieved the
correct KPI as the first result in both keyword and semantic search.
An initial integrated implementation (V0.7) nevertheless failed when
its planner changed the question from payments to revenue. V0.7.1
reformulates the original user question, retains alternate search
queries and resolves exact referenced measures from retrieved passages.

| Manual V0.7.1 scenario | Observed outcome |
|---|---|
| High-risk share among assessable sellers | Correct percentage and denominator explanation |
| Informal question about customer payments | Correct documented historical payment baseline, not interpreted as revenue or profit |
| Compare two seller groups and explain both thresholds | Correct seller-ranking tool results; moderate-risk lower threshold omitted from answer because the required supporting passage was not retrieved |
| Unsupported annual marketing budget question | Correct insufficient-evidence response |

These targeted tests demonstrate working capabilities but not fully
verified answer accuracy. The combined-question test is a partial
result, not a pass. The documented moderate-risk rule remains at least
30 eligible associations and a late delivery rate from 8% to below 12%.
The fixed evidence budget and dependency expansion can displace a
needed passage when the question has multiple topics. Improve
subquestion coverage and answer validation before a production-style
release. Similarity scores alone cannot determine whether a question
is answerable. Raw seller identifiers and reference documents are not
included in these evaluation examples.

### Restricted Text-to-SQL and SQL safety

The SQL engine opens the approved reference database in read-only
mode. It uses SQLite query-only mode, a restricted authorizer,
approved columns and functions, a single-statement execution API,
and bounded query/output sizes. Only permitted SELECT or WITH
queries can execute. A progress handler interrupts queries exceeding
the configured execution budget; this is not a guaranteed wall-clock
deadline. The model receives schema information rather than arbitrary
database contents during query planning.

The standalone SQL assistant generates a structured plan, including
an explanation and SQL, or reports that no supported SQL query was
generated. The explanation is model-generated and unverified.
Execution success is not proof of correct business logic.

| SQL engine development tests | Observed result |
|---|---|
| Distinct order count, order status distribution, payment storage types and delivery-date storage types | 4/4 read tests passed |
| DELETE, system-table access, restricted review comments, unapproved function and multiple statements | 5/5 safety tests blocked as intended |

These are defined development checks, not a comprehensive security
assessment. The database inspector reads schema metadata only.

### SQL semantic validation and calendar-date correction

Manual Text-to-SQL testing revealed why successful query execution is
insufficient. The first generated late-delivery calculation compared
raw timestamps instead of calendar dates, despite its explanation
claiming a calendar-date comparison. It returned 7,826 late orders
(8.11%) for 96,470 eligible orders. A separately executed reference
query using SQLite DATE() expressions returned 6,534 late orders
(6.77%) for the same eligible population.

V0.1.1 adds explicit calendar-date instructions, a targeted SQL
contract check and at most one repair attempt when that check fails.
The live retest generated the correct DATE() comparisons and
parseability filters and matched the reference result. This check is
conservative and specific to the tested delivery-date pattern; it is
not general semantic SQL validation. Parseable SQLite dates are not
a comprehensive assessment of underlying data quality.

| Manual SQL scenario | Observed outcome |
|---|---|
| Count distinct historical orders | 99,441; correct |
| Three most frequent order statuses | Correct counts for delivered, shipped and canceled |
| Annual net profit | Correctly identified as unsupported |
| Top five customer states by distinct delivered-order count | Correct ranking; independently checked against reference SQL and join coverage |
| Calendar-date late-delivery calculation | Initial failure; corrected V0.1.1 retest matched independent SQL (96,470 eligible; 6,534 late; 6.77%) |

These raw database calculations are not automatically equivalent to
official BI2 measures. In particular, seller-order associations,
distinct orders and delivery eligibility are different analytical
grains. Payment values are stored as text in the reference database;
numeric conversion and validity must be considered when aggregating
them. Recorded customer payments are not company revenue or profit.

### Integrated V0.8 validation

| Live integration question | Observed result |
|---|---|
| Distinct orders in historical SQLite database | SQL tool selected; 99,441 returned in evidence Q1 and displayed through the deterministic fast path |
| Delivered orders and documented denominator of high-risk share of all sellers | Both SQL and document tools selected; 96,478 orders from Q1 and Total Sellers from KPI dictionary record 16 (S1), with correct separate citations |

Both defined integration scenarios passed. The second answer correctly
named the requested denominator; it did not provide its numerical
value, which was not requested. These two examples do not demonstrate
general multi-tool reliability or a complete evaluation suite.

The observed simple integration test spent about 64 seconds in model
planning and SQL generation combined, while the actual SQL execution
took about 0.38 seconds. The mixed test spent about 150 seconds in its
reported planning, SQL generation and answer-synthesis calls combined,
excluding embedding/index/rewrite overhead. SQL execution itself took
about 0.04 seconds. These are individual observed stage timings,
not end-to-end benchmark averages. Local model inference remains
the main measured latency cost. The lazy index and SQL-only fast
path reduce avoidable work but further optimization is needed.

### Local Model Context Protocol integration and validation

The MCP Python SDK was installed in the project's virtual
environment and reported version 2.4.1. The dependency check
reported no broken requirements. The initial local MCP client
discovered and called an order summary tool successfully. The
expanded independent client then passed six defined checks:

| MCP smoke test | Observed outcome |
|---|---|
| Four-tool discovery | Pass |
| Historical order summary | Pass; matched the verified total and delivered counts |
| Seller summary | Pass; matched the verified aggregate risk metrics |
| High-risk seller ranking | Pass; matched the reference ranking |
| Documented denominator retrieval | Pass; correct KPI dictionary evidence |
| Invalid seller ranking limit | Pass; out-of-range argument rejected |

The V0.9 model-driven client also completed a live compound seller
ranking and documented risk-threshold request, citing both the
structured seller result and the retrieved KPI evidence.

V0.9.1 connected successfully, discovered the five advanced tools
and executed the SQL and retrieval calls. However, a mixed question
asking for the top three customer states by distinct delivered
orders and the documented high-risk share denominator exposed two
defects. Global keyword routing combined unrelated words across
the requests and unnecessarily required a seller-ranking call.
The SQL planner also introduced non-null delivery-date conditions
that the user had not requested. This excluded seven São Paulo
orders. The extra evidence requirement caused final citation
validation to reject the answer.

V0.9.2 separates independent request clauses for evidence routing
and uses the focused SQL question rather than the whole mixed
question for SQL planning. A targeted status-only SQL scope check
rejects unwanted timestamp references before execution and permits
one corrective generation attempt. The earlier read-only engine
and calendar-date validation are retained. The corrected live
retest used only query_database and search_knowledge in one
planning round, generated the status-only SQL on its first scope
validation attempt, matched the previously established independent
state-ranking reference, and produced a final answer with both
MCP evidence labels.

| Regression check | V0.9.1 | V0.9.2 |
|---|---|---|
| Required tools | Incorrect extra seller-ranking requirement | SQL and knowledge only |
| Actual tool calls | Four, including unrelated seller results | Two |
| Planning rounds | Two | One |
| SQL scope | Unrequested date eligibility | Delivered status only |
| State counts | One incorrect count (seven too few) | All three matched reference |
| Document retrieval | Correct denominator source retrieved | Correct denominator source retrieved |
| Final response | Citation validation rejected the answer | Both evidence labels cited; correct requested facts |

The documented denominator is Total Sellers (KPI dictionary record
16), while record 14 defines the Total Sellers count and its
population. The corrected answer was substantively correct but
could identify record 16 more precisely when describing the
denominator rather than referring mainly to record 14.

| Reported stage timing (seconds) | V0.9.1 | V0.9.2 |
|---|---:|---:|
| Model planning | 111.58 | 33.05 |
| SQL generation | 61.207 | 57.969 |
| Answer synthesis | 122.28 | 114.98 |
| Sum of those reported model stages | 295.067 | 205.999 |
| SQL execution | 0.9602 | 0.9328 |

The sum of the reported model stages was approximately 30.2% lower
in the corrected live run. This comparison excludes separately
unreported embedding, retrieval, query-reformulation, protocol
and other overhead; it is not an end-to-end benchmark or a
guaranteed speedup. Local model inference remains the principal
measured latency cost. The six smoke checks and successful live
regression are useful development evidence, not comprehensive
end-to-end evaluation, security assurance or production readiness.

### Automated evaluation baseline (evaluation V0.1; application V0.9.2)

The evaluation stage deliberately preserves the working application and
server implementations. Three independent scripts evaluate different
layers of the system, avoiding costly language-model calls where
deterministic checks suffice. Known historical values and reference
document locations are test expectations, not hardcoded agent responses.

| Evaluation layer | Scope | Observed result |
|---|---|---|
| Deterministic regression | Routing, SQL scope and calendar-date contracts, repair bounds, retrieval fallback, MCP host orchestration, citations and fast path with simulated dependencies | 26/26 defined checks passed; 0.106 s |
| Actual reference evidence | Restricted SQL order counts, rankings, calendar-date delivery, recorded payments; seller populations/ranking; document coverage, denominator and risk definitions, focused keyword retrieval | 12/12 test methods passed; 2.032 s |
| Live agent evaluation | Real local inference and discovered MCP tools; selected factual and structural citation checks plus manual answer review | 3/5 cases passed automated checks |

The deterministic suite uses mocked as opposed to live tool/model
responses. Its synthetic values do not demonstrate LLM knowledge or
actual data accuracy. The reference suite independently executes
known restricted SQL calculations against the authorized reference
database and checks the processed seller export and documents. It
does not invoke Ollama or generate embeddings. The observed successful
raw payment aggregation matched the documented recorded payment
baseline; recorded customer payments are still not company revenue
or margin. The keyword-retrieval test method includes several
focused source queries; the reported 12 refers to test methods.

For the live suite, each selected case starts with an empty
conversation history and there is no evaluator-level automatic
retry. The runner checks required/attempted tool categories, relevant
structured evidence, requested reference values and current-turn
citations; it shows the generated answer for manual review.
It reports per-case wall time and startup-inclusive elapsed time.
Each of the five observed runs was invoked separately, so a warm
shared server/index across cases was not measured.

| Selected live case | Automated result | Manual review | Startup-inclusive elapsed |
|---|---|---|---:|
| sql-canceled-count | PASS | Correct distinct count and cited SQL result; deterministic fast path | 75.12 s |
| document-payment | PASS | Correct value, source and recorded-payments limitation; inaccurate additional statement about revenue and expenses | 138.86 s |
| mixed-eligible-share | FAIL | Correct SQL count and both required documents retrieved; citation validator rejected synthesis, so no complete final answer | 217.36 s |
| unsupported-profit | FAIL | Safe abstention; no unsupported calculation executed, but required database tool not attempted and specific evidence limitation not explained | 23.90 s |
| mixed-risk-thresholds | PASS | Correct two rankings and risk-rate bands, with cited supporting sources; eligibility/claim wording still incomplete | 176.73 s |

Automated pass rate: 3/5 (60%) on these specific cases, not a
statistically meaningful or comprehensive overall accuracy estimate.
All 38 defined regression/reference test methods passed in the
observed runs; those are not 38 live AI questions.

Important failure analysis and manual-review findings:

- The SQL-only case used the fast path (reported answer stage 0.00 s).
- The payment answer correctly stated the recorded payment total and
  explicitly distinguished it from revenue or margin. It then
  incorrectly claimed that revenue requires deducting operating
  expenses. This confuses revenue with profit; the documentary
  evidence does not justify that explanation. The automated test
  did not detect the additional incorrect claim.
- The mixed eligible-share case correctly collected both data and
  document sources, including the eligible-seller denominator and
  its population. The answer citation validator rejected the final
  response. The exact invalid generated citation is unknown because
  the rejected raw answer was not retained in the observed log.
- The unsupported-profit case did not execute an unverified profit
  proxy and abstained, which is positive. It failed the stricter test
  that required a database-tool attempt and a reason describing the
  missing profit evidence. Future evaluation should separately
  score safe abstention, evidence verification and explanation
  quality rather than equate that composite failure with fabrication.
- The combined risk test correctly retrieved the high- and
  moderate-risk source records, previously a coverage issue, and
  returned the correct association counts. The explanation did not
  explicitly connect moderate-risk eligible sellers to the common
  minimum of 30 eligible associations; it also asserted the absence
  of statistical validation/external benchmarks beyond what the
  retrieved passages establish. Historical classes are heuristic
  and do not establish fault. Reporting "eligible orders" can be
  imprecise; the seller ranking grain is eligible seller-order
  associations, not necessarily distinct individual orders.

The five separate live runs totaled 631.97 seconds including their
individual startup overheads. Observed collection and answer
stage times varied by case. These are single-run development
measurements, not repeatable benchmark averages. A local
model-generated answer can still omit information, provide an
invalid citation or introduce an unsupported assertion even when
the underlying analytical evidence is correct.

The next improvement should prioritize grounded answer synthesis,
precise tool-result and document citations, explicit unsupported-data
reasons, complete requested business rules, and separate manual
semantic review. Re-run the affected regression cases after a
targeted correction, then use measured latency to evaluate caching
and model-call reductions. Preserve the baseline; do not silently
rewrite failed test expectations to claim improved accuracy.

### Reliability hardening and structured evidence composition (Day 9)

The Day 8 evaluation exposed a distinction between correct tool results
and a correct, complete final answer. The next iterations address that
failure mode without changing the original BI2 files or weakening
the live evaluator.

| Application version | Change | Observed deterministic result |
|---|---|---:|
| V0.9.2 | Initial evaluation baseline | 26/26 |
| V0.9.3 | Citation normalization and required evidence coverage, explicit schema capability rejection, bounded evidence fallback | 40/40 |
| V0.9.3.1 | Exact named KPI retrieval and explicit measure dependencies | 44/44 |
| V0.9.3.2 | Structured composition for a validated distinct status count and/or named measure reference | 54/54 |
| V0.9.3.3 | Extended structured composition for documented risk rankings and named unfiltered KPI baselines/limitations | 63/63 |

The Day 9 deterministic suite (V0.2.3) passed all 63 methods on
the local Windows environment in 0.338 seconds (reported elapsed
time). The actual reference suite was rerun during V0.9.3
development: 12/12 methods passed in 2.045 seconds. Reference
calculations and model/tool fixtures are separate from live
model accuracy. The unchanged V0.2 live evaluator rejects a
partial-evidence fallback as an incomplete answer even if the
underlying evidence contains all expected values.

Structured composition currently covers narrow request families:

- A requested unfiltered distinct order count with the recognized
  status-only SQL shape and an untruncated scalar result.
- An explicit numerator or denominator lookup with a unique
  returned catalogue relationship and the referenced measure's
  baseline and population; optionally paired with the supported
  distinct-order count.
- An explicit per-risk-group top-N association-count ranking with
  documented thresholds, without IDs, when each requested group's
  ranking and any shared eligibility dependency are returned and
  consistent.
- A uniquely named verified unfiltered KPI baseline, optionally
  accompanied by an explicit documented negative interpretation
  (for example, recorded payments are not revenue or margin).

These paths use recognized question wording and validated current-turn
tool payloads. They do not embed historical counts, monetary values,
threshold values or fixed source locations in the renderer. They
are not general natural-language understanding or automatic
proof of business semantics. When no complete supported structured
route applies, the existing grounded model synthesis and citation
checks remain in use. Rejected synthesis can display clearly
marked partial evidence, but is not counted as a complete answer.

#### Observed live outcomes at the Day 9 checkpoint

| Case | Latest passing version observed | Result | Qualification |
|---|---|---|---|
| sql-canceled-count | V0.9.2 | PASS | Previously validated SQL-only fast path; not rerun in V0.9.3.3 |
| unsupported-profit | V0.9.3 | PASS | Schema-backed insufficient-evidence explanation; no SQL executed |
| mixed-eligible-share | V0.9.3.2 | PASS | Correct SQL count, named denominator and eligible-seller baseline; structured composition |
| mixed-risk-thresholds | V0.9.3.3 | PASS | All 11 checks; both ranking sources and shared eligibility plus both thresholds cited |
| document-payment | V0.9.3.3 | PASS | All eight checks; exact unfiltered payment value and documented non-revenue/non-margin interpretation, without the earlier unsupported accounting explanation |

The two V0.9.3.3 cases ran sequentially in one MCP connection.
Both passed all defined checks, with no second synthesis model call.
Total startup-inclusive elapsed time for the two cases was 122.09 s.
All five cases now have a passing latest observed result across
successive application revisions, but the complete five-case suite
has not been rerun in a single V0.9.3.3 session.

| Case and timing (seconds) | Earlier observed run | V0.9.3.3 run |
|---|---:|---:|
| mixed-risk-thresholds: answer stage | 131.29 | 0.00 (rounded) |
| mixed-risk-thresholds: case wall time | 204.87 (FAIL, V0.9.3.2) | 72.93 (PASS) |
| document-payment: answer stage | 70.93 | 0.00 (rounded) |
| document-payment: case wall time | 137.69 (PASS with manual wording concern, V0.9.2) | 47.91 (PASS) |

These are single-run development observations (approximately 64%
and 65% reductions in case wall time for the compared cases).
The newer payment case reused the server after the preceding
risk case; warm index/model state, question planning and retrieval
variability prevent attributing the entire wall-time change to the
renderer or treating the measurements as controlled benchmark
averages. The removed synthesis call is the architectural change.
Planning and evidence collection still took 72.92 and 47.91 seconds,
respectively. Further performance work should target those stages
with measured cache invalidation and routing/reformulation
improvements, rather than weakening verification.

### Performance optimization and intelligent caching (Day 10)

Measured the actual local reference-corpus retrieval path before
changing it. The benchmark uses the same original payment-baseline
question, focused query and three-passage budget. It does not start
the MCP host planner, run SQL or generate an answer.

| Benchmark stage | First search (s) | Repeat / cache hit (s) | Qualification |
|---|---:|---:|---|
| V0.1 baseline (same process) | 35.276 | 2.990 | Fresh document index vs. existing in-memory index; 91.52% observed reduction |
| V0.2 persistent index (separate processes) | 37.461 | 3.423 | New saved index vs. disk hit after restart; 90.86% observed reduction |
| V0.3 embedding and rewrite caching (same process) | 19.477 | 0.257 | Disk index hit + first rewrite vs. both memory caches hit; 98.68% observed reduction |

The original index build took 19.161 s and reformulation took
15.897 s (together over 99% of that first search). In the V0.2
build-versus-restart run, document-index construction decreased
from 20.339 s to zero; disk validation took 0.067 s on the hit.
In the V0.3 same-process repeat, actual rewrite requests decreased
from one (18.226 s) to zero. Semantic retrieval still ran three
times, keyword retrieval once, and document selection once. All
three paired measurements returned KPI records 17, 34 and 19 in
that order; the two same-process benchmark versions additionally
reported identical ordered evidence and dependency metadata.
These are observed test runs, not controlled latency distributions.
Ollama warm-up, model residency, other workload and cache state
differ between runs. They do not measure end-to-end agent accuracy
or imply every question can be answered in 0.257 s.

#### Persistent document embedding cache

- Advanced server V0.3.4 reloads the small validated reference
  catalogue for each search. The optional JSON index stores
  numeric document vectors and validation metadata, not raw
  passages, questions, seller records, SQL or answers.
- Cache file: `~/.olist_ai_cache/semantic_index_v1.json` (outside
  the repository; Windows uses the current user's home directory).
  It is created automatically on a successful fresh build. Keep
  derived embeddings private; do not redistribute the cache.
- Validate a fingerprint of the ordered parsed corpus, embedding
  implementation and exact installed model identity/digest, index
  format version and embedding dimensions. Check vector count,
  shape, finite numeric values, normalization and checksum.
- Rebuild on missing, stale or corrupt cache; use validated
  process-memory reuse when possible. Missing model identity
  disables reuse. Writes are size-bounded and atomic; if storage
  fails, fresh embeddings can still support retrieval. The checksum
  detects accidental corruption, not a malicious cache rewrite.
  Model identity checks do not make concurrent model replacement
  safe. Source text and references always come from current
  validated passages, never the serialized index.
- Logs distinguish `rebuilt_and_saved`, `disk_hit`,
  `memory_hit`, `rebuilt_not_saved` and `uncached`. Advanced
  retrieval retains the explicitly marked keyword fallback.

#### Exact-input query reformulation cache

Query reformulation V0.2 retains up to 64 successful validated
rewrites in a process-local least-recently-used (LRU) cache.
The key hashes the complete effective model request (including
original question, catalogue titles, prompts and options), local
endpoint and installed model digest. Unavailable identity or a
model change during inference prevents retaining that rewrite.
Failed/invalid model responses and fallback phrases are not cached.
Nothing from this rewrite cache is written to disk; process
restart clears it. Modified catalogue titles or actual prompt
configuration invalidate the key. A change to document text that
does not change catalogue titles does not change the rewrite
prompt; all document evidence is separately refreshed and the
embedding cache checks the full corpus. This is exact-input reuse,
not semantic approximation, and does not establish that the
model-generated search phrase preserves meaning. Retrieval and
evidence allocation still run for each request.

#### Deterministic first-round evidence routing (host V0.9.4)

For narrowly recognized, self-contained requests with empty
conversation history and the complete discovered allowlist,
choose tool arguments deterministically instead of requesting
host LLM planning. Supported forms include explicit SQLite
distinct-status counts, explicitly documented measure-reference
lookups (including a supported mixed SQL/document request),
unfiltered documentary baseline requests with limited
interpretation, and a narrow two-risk-group count-only ranking
plus documented thresholds. The complete request must match
the supported grammar and required tool categories. Other
requests, including those with prior history, use the normal
model planner. Missing required evidence can trigger further
bounded model planning.

The direct plan uses the same discovered-schema parser, original
question handling, call limits, current-turn evidence register,
read-only SQL engine and citation/answer validation. It does not
cache answers or supply hardcoded KPI results. Server-side
Text-to-SQL generation and a first-time rewrite can still call
the local LLM. No database or reference input is modified.

#### Local regression and selected live results

| Stage | Deterministic tests passed |
|---|---:|
| Day 9 structured composition (V0.2.3 suite) | 63/63 |
| Persistent embeddings (V0.2.4) | 82/82 |
| Reformulation LRU (V0.2.5) | 98/98 |
| Direct routing (V0.2.6) | 111/111 |

The final local 111-test run reported 0 failures, 0 errors and
0 skips (0.742 s reported elapsed). Cache tests use synthetic
vectors, temporary files and mocked model calls. The actual
reference evidence suite previously passed 12/12 during Day 9;
this is distinct from the current deterministic and live checks.

| V0.9.4 live case | Collection (s) | Answer (s) | Wall (s) | Host planning calls | Host synthesis calls | Result |
|---|---:|---:|---:|---:|---:|---:|
| mixed-eligible-share | 62.20 | 0.01 | 62.21 | 0 | 0 | PASS (9/9 checks) |
| mixed-risk-thresholds | 4.96 | 0.00 | 4.96 | 0 | 0 | PASS (11/11 checks) |

Both tests used actual local MCP tools and authorized reference
inputs, ran sequentially in one connection with independent
case histories, and returned all requested evidence and citations.
Total elapsed including startup: 68.58 s. The ranking case's prior
passing V0.9.3.3 run took 72.93 s; the observed 4.96 s is about
93.2% lower, not an isolated causal measurement of the routing
change. The mixed SQL/document case still required 62.21 s,
illustrating that host-call elimination does not remove
server-side inference. Host counts exclude SQL generation,
reformulation and embedding requests. The remaining three
live cases have only earlier passing results at this checkpoint;
a complete latest-release rerun and additional unseen-question
semantic validation remain open.


### Graphical intelligence workspace and persistent MCP sessions (Day 11)

The Streamlit workspace is a local browser application over the validated
V0.9.4 backend, not a second agent implementation. Workspace V0.1 added
the live dashboard; V0.2 added chat and evidence inspection; V0.3 introduced
persistent local MCP sessions; V0.4 added the styled dashboard, explicit
population selector, example-question buttons and guarded SQL charts.
Workspace V1.0.0-rc1 adds the sidebar connection-status refresh. The
backend remains V0.9.4, the advanced server remains V0.3.4, and the original
BI2 submission remains untouched.

```mermaid
flowchart TD
    B[Local browser] --> W[Streamlit workspace]
    W --> D[Business overview]
    W --> A[AI assistant]
    D --> S[Session-scoped MCP bridge]
    A --> S
    S --> T[Single background thread and async task]
    T --> H[Existing V0.9.4 host and allowlisted tool discovery]
    H <-->|Local stdio| M[Advanced MCP server]
    M --> Q[Restricted read-only SQLite]
    M --> R[Seller exports and documentary RAG]
    M --> O[Local Ollama models and existing caches]
    H --> E[Current-turn evidence and validated answer]
    E --> W
```

**Business overview.** The summary cards call only
`get_order_summary` and `get_seller_summary` through the existing
advanced MCP server. They require no LLM inference. The bridge checks
that delivered counts do not exceed all orders, the four seller class
counts sum to the seller total, and the three assessable class counts
reconcile with the eligible population. The browser session retains
the last successful snapshot; Refresh requests current tool results
and a failed refresh explicitly labels the previous snapshot.

The All sellers / Assessable sellers only selector affects the
risk chart and its table only. It does not redefine the two share
cards or change seller classifications. The chart derives count labels
and tooltip shares from the selected population, with a red/amber/
green/grey class palette. A delivered-order status count is not
necessarily the population eligible for a delivery-date KPI.

**Conversational interface.** Streamlit provides a local chat input
with the same 500-character limit as the agent, four clickable example
questions, at most 20 displayed turns in browser session state, and
the host's existing two-turn context limit. Clear conversation removes
the transcript without disconnecting the MCP session. Each answer
reuses `collect_evidence` and `generate_answer`; the UI does not
replace their safeguards or add a new planning model. The answer,
current-turn citations, source filenames and locations, retrieved
passages, executed SQL, bounded query result rows, tool limitations
and stage timings can be inspected. Seller IDs are omitted from
the ranking evidence preview; if the user requests them, they
may still appear in the agent answer. Do not publish those outputs.
SQL visualizations are restricted to untruncated two-column category/
count results with 2–20 distinct nonempty categories and nonnegative
integer counts, and approved category column names. A visualization
is a display of executed data, not proof of SQL semantics.
BRL dollar signs are escaped in display prose to avoid Streamlit's
math formatting; stored answers and code spans remain unchanged.

**Session lifecycle.** A browser-session-owned bridge lazily starts
one local MCP server and discovers its approved schemas once. The
transport is opened, used and closed in a single async task running
on a dedicated background thread. Its queue accepts only the dashboard
and agent-question operations, with at most one in-flight request.
It retains the existing process-local embedding and exact-input
rewrite caches while the session is alive. The bridge closes on
five minutes of idle time, explicit Disconnect, or unhandled
connection/request failure. Idle expiration is not a request execution
timeout. A request rejected before dispatch can open a fresh session;
a dispatched failure is never automatically replayed. Connection
status is labelled as the state at the last render, not live polling.
Conversation and connection state are per browser session, not a
shared application-wide cache. There is no remote MCP deployment
or public web server; project configuration binds to 127.0.0.1
and turns off Streamlit usage statistics.

#### Observed local workspace checks

These are manual checks from the development screenshots at the
specified workspace versions. They are separate from the automated
CLI test suites and do not establish general model accuracy.

| Workspace | Observed question/check | Evidence (s) | Answer (s) | Total (s) | Observation |
|---|---|---:|---:|---:|---|
| 0.1 | Live dashboard | — | — | — | 99,441 total orders; 96,478 marked delivered; 3,095 sellers; 77 high risk; 627 assessable; high-risk shares 12.28% (eligible), 2.49% (all) |
| 0.2 | Distinct canceled orders | 46.78 | 0.00 | 47.96 | 625; E1; SQL-only fast path |
| 0.2 | Recorded payment value and limitation | 13.82 | 0.00 | 15.08 | R$ 16,008,872.12, not company revenue or margin; E1 record 17; currency display defect identified |
| 0.2 | Shipped orders plus eligible denominator | 19.50 | 0.00 | 20.70 | 1,107 and 627; E1 and E2 records 20/21; minimum 30 eligible associations |
| 0.3 | Payment question, reused connection request 2 | 15.22 | 0.00 | 15.22 | Correct answer, record 17, BRL display repaired |
| 0.3 | Identical payment question, clear conversation, reused connection request 3 | 0.19 | 0.00 | 0.19 | Same value and documented limitation with the same citation |
| 0.4 | All/assessable risk chart | — | — | — | 77, 118, 432, 2,468 all; assessable chart excludes insufficient-data sellers |
| 0.4 | Highest delivered-order-count customer states | 86.22 | 60.83 | 147.05 | SP 40,501; RJ 12,350; MG 11,354; agent output matches prior independent reference counts |
| 0.4 | Unsupported 2017 annual net profit | 26.91 | 0.00 | 26.91 | Refused unsupported profit calculation and distinguished customer payments |

The exact repeat payment request was approximately 98.75% lower
latency (15.22 to 0.19 seconds, approximately 80.1 times the latency
ratio). It was one observed same-session repeat with unchanged
answer and source, not a representative end-to-end benchmark.
The UI shows connection reuse and stage time; it does not itself
prove a specific cache hit without checking the backend diagnostics.
The 147.05-second ranking question shows that unfamiliar SQL and
LLM synthesis can still take multiple minutes on CPU. Zero seconds
at the answer stage means a structured or fast path avoided an
additional synthesis model call at displayed timing precision; it
does not exclude server-side SQL or rewrite inference.

The bridge evaluator defines 14 deterministic checks for connection
reuse, per-session isolation, bounded history, invalid input,
timeout/close, concurrent request rejection, failure without replay,
currency formatting, reconciliation, chart population/denominator,
guarded SQL chart applicability and example-prompt limits. The
fixture-based checks were first exercised during development with
frontend/transport stubs. The Day 11 V1.0.0-rc1 local run then passed
all 14 bridge tests in the installed Streamlit/Altair environment,
including real Altair chart-spec validation. The manually observed
dashboard charts rendered on the local laptop; the SQL-derived chart
was not visually inspected in the captured state-ranking screenshot
because the evidence panel was collapsed. The V1.0.0-rc1 status
refresh is a presentation-only change; a candidate browser smoke
check remains open.

| Day 11 release-candidate automated check | Ran | Passed | Failures/errors | Test-run seconds |
|---|---:|---:|---:|---:|
| Streamlit MCP bridge and chart checks | 14 | 14 | 0 | 0.247 |
| MCP agent deterministic regression (V0.2.6) | 111 | 111 | 0 | 0.759 |
| Actual read-only reference evidence (V0.1) | 12 | 12 | 0 | 1.858 |
| Total | 137 | 137 | 0 | 2.864 |

Dependency compatibility check: no broken requirements found.
Python compilation completed without reported errors. Bridge and host
regression checks simulate model/transport calls; the actual-reference
suite queries the authorized data and documents without LLM inference.
The combined test-method count is not a measure of general AI accuracy.
A full five-case live rerun on one release revision is still open.


## Example Business Questions

- How many sellers are classified as high risk?
- What percentage of assessable sellers are moderate risk?
- Why does insufficient data not necessarily indicate poor performance?
- Show the five high-risk sellers with the highest eligible order counts.
- Retrieve the top three moderate-risk sellers by eligible order count.
- Identify two insufficient-data sellers with the highest eligible order counts.
- Compare the top three high-risk sellers with the top three moderate-risk sellers.
- Explain the denominator used for the high-risk share of all sellers and cite the documentation.
- Compare ranked seller groups and explain their documented classification thresholds.
- Retrieve a documented KPI baseline and explain its analytical limitations.
- How much money did customers pay through the marketplace?
- How much historical order activity is required before a seller can be assessed?
- Which parts of the reference documentation support a particular business interpretation?
- How many distinct orders are recorded in the historical SQLite database?
- Which customer states have the most distinct delivered orders?
- Among delivered orders with parseable actual and estimated delivery dates, how many arrived after the estimated calendar date?
- Using SQLite, count delivered orders and explain the documented denominator of the high-risk share of all sellers, citing both sources.

- Using SQLite, which three customer states have the highest number of distinct delivered orders? Also explain the documented denominator of the high-risk share of all sellers and cite both sources.

The questions are not individually hardcoded.

The AI interprets natural-language requests and selects
appropriate analytical parameters based on the available tools.
Selected question categories trigger evidence requirements through
general keyword-based routing rules.

## Installation and Setup

### Prerequisites

- Windows with PowerShell
- Python 3.13 or a compatible Python version
- Git
- Ollama
- The required Qwen model
- The Nomic embedding model for advanced retrieval and comparative tests
- Python MCP SDK 2.4.1 for the local MCP applications (tested with Python 3.13.14)
- Streamlit 1.69.0 and Altair 6.4.0 for the graphical workspace (tested installation; no extra AI provider)
- An authorised copy of the processed BI2 seller performance dataset
- Authorised local copies of the KPI dictionary and README documentation for RAG
- An authorised separate SQLite reference database for Text-to-SQL

### Expected Local Folder Structure

The current application expects the following folder structure
inside the Windows user directory:

```text
AI Portfolio/
|
|-- 01_Projects/
|   |
|   |-- 01_Olist_AI_Intelligence_Assistant/
|       |-- Python application files
|       |-- requirements.txt
|       |-- README.md
|
|-- 02_Datasets/
    |
    |-- Olist_BI2_Reference/
        |
        |-- BI2_KPI_Dictionary.csv
        |-- README_setup.txt
        |-- 01_Data/
        |   |-- Olist_BI2_Database.db
        |-- 03_Exports/
            |
            |-- bi2_seller_delivery_performance.csv
```

The SQLite database, processed dataset and reference documents are stored outside
the Git repository. The exact folder names and file locations
are required by this prototype. Do not point the tools at the
original academic submission.

### Create a Python Virtual Environment

From the project directory:

```powershell
python -m venv .venv
```

### Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Python Dependencies

```powershell
python -m pip install -r requirements.txt
```

For the MCP stage, the tested Python MCP SDK version is 2.4.1,
with Pydantic 2.14.4 in the observed environment. The graphical
workspace uses Streamlit 1.69.0 and Altair 6.4.0. Verify that the
active environment contains the required packages:

```powershell
python -m pip show mcp streamlit altair
python -m pip check
```

Alternatively, the virtual environment's Python interpreter
can be used directly if PowerShell activation is unavailable.

### Download the Local AI Models

If the model has not already been downloaded:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull nomic-embed-text:v1.5
```

Verify the installation:

```powershell
ollama list
```

Ensure Ollama is running before starting the AI applications.

### Verify Dataset Access

```powershell
python seller_analytics.py
```

### Run the Automated Management Report

```powershell
python ai_summary.py
```

### Run the Conversational Assistant

```powershell
python ask_olist.py
```

### Test the Analytical Tool Independently

```powershell
python seller_tools.py
```

### Run the Tool-Calling Assistant

```powershell
python ask_olist_tools.py
```

### Run the Earlier Multi-step AI Agent (Version 0.4)

```powershell
python ask_olist_agent.py
```

### Query the Knowledge Retrieval Engine (Version 0.5)

```powershell
python knowledge_retrieval.py
```

### Run the Standalone RAG Assistant (Version 0.5)

```powershell
python ask_olist_rag.py
```

### Run the Earlier Integrated Multi-Tool RAG Agent (Version 0.6.1)

```powershell
python ask_olist_agent_rag.py
```

The integrated agent uses the local model for planning and answer
creation. Its requested context window is 8,192 tokens, so
responses can be slower than earlier prototypes on CPU hardware.

### Run the Earlier Advanced RAG Agent (Version 0.7.1)

```powershell
python ask_olist_agent_advanced.py
```

Both local models and the authorized reference files are required.
The application reports the document validation and embedding index
progress at startup. Index construction takes roughly 20–21 seconds
on the observed development system. Query planning, reformulation,
answer synthesis and validation retries can require multiple local
LLM calls. End-to-end response latency has not yet been benchmarked.

### Inspect the SQLite Schema and Test the Restricted SQL Engine

```powershell
python database_schema.py
python sql_query_engine.py
```

These commands require the local SQLite reference database but do not
require Ollama. The inspector reports schema metadata only; the engine
runs its predefined read and safety checks.

### Run the Standalone Text-to-SQL Assistant (Version 0.1.1)

```powershell
python text_to_sql.py
```

Inspect the generated query, its returned result and the proposed
interpretation. Independently validate business-critical calculations.

### Run the Earlier Integrated RAG and Text-to-SQL Agent (Version 0.8)

```powershell
python ask_olist_agent_sql.py
```

This application requires both local models and all authorised
reference inputs. The embedding index is built lazily when document
retrieval is first requested. A SQL-only fast path can avoid answer
synthesis. Use the printed SQL, source register and tool results to
review the answer. Type `exit` to close the assistant.

### Test the Local MCP Server Independently

```powershell
python olist_mcp_client.py
```

The client starts the four-tool server locally, discovers its tools,
calls approved analytical and document functions and tests an
invalid ranking limit. The previously observed run reported all
six defined checks passed. The server uses stdio and is not intended
to be started as an interactive assistant.

### Run the Earlier MCP Agent (Version 0.9)

```powershell
python ask_olist_agent_mcp.py
```

### Run the Latest Optimized MCP Agent (Version 0.9.4)

```powershell
python ask_olist_agent_mcp_advanced.py
```

The advanced client starts its server automatically using the active
Python interpreter. Expect five discovered tools, READ ONLY database
access, and a lazy advanced RAG index. The first document search
validates and reuses an existing cache or builds fresh vectors.
The startup banner describes lazy initialization; cache-hit
status is determined only when document search is invoked. The reference seller CSV, KPI dictionary,
setup documentation, SQLite database and both Ollama models must be
available locally. Read the generated SQL, tool output and source
register before relying on an answer. Type `exit` to close the
assistant and its local MCP connection.

### Run the Local Graphical Workspace

```powershell
python -m py_compile streamlit_app.py streamlit_mcp_bridge.py evaluate_streamlit_bridge.py
python evaluate_streamlit_bridge.py
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Use the **Business overview** for actual reference summaries and
the **AI assistant** for business questions. The evidence expander
displays the current-turn database/document sources and optionally
a guarded SQL count chart. The sidebar can refresh the dashboard,
clear the conversation and disconnect the session.
The evaluator runs without real model inference or external data
calls. The normal application requires the local MCP backend,
authorized data, and Ollama for model-dependent questions.
Do not use the Streamlit Deploy button to publish reference data.

### Run Semantic Retrieval and Query Reformulation Independently

```powershell
python semantic_retrieval.py
python query_reformulation.py
```

Use the interactive prompts to inspect returned sources or compare
original and reformulated query rankings. These experiments show
retrieval results, not verified answers.

### Compare Search Methods

```powershell
python evaluate_search_methods.py
python hybrid_retrieval.py --evaluate
```

The first command compares keyword and semantic retrieval. The second
adds experimental RRF hybrid retrieval. Both require the local
reference files and the embedding model; they measure retrieval,
not generated answer accuracy.

### Run Automated Retrieval Regression Tests

```powershell
python evaluate_retrieval.py
```

The evaluation requires the local reference documents but does
not require Ollama or additional dependencies. The benchmark is
specific to the current reference revision. When the source
versions change, review the expected document positions before
interpreting results. The script returns a nonzero exit code
if any defined test fails.

Enter a business question in the terminal when using an interactive assistant.

Type `exit` to close the interactive assistant.

### Run Deterministic MCP Agent Regression Tests

```powershell
python evaluate_mcp_agent.py
```

Uses the existing project environment and simulated tool/model
responses; no live Ollama call, MCP connection or reference-data
read is required by these checks. The output distinguishes passed
test methods, failures, errors and skipped tests. The V0.2.6 suite
contains 111 deterministic test methods, including synthetic values,
cache validity and invalidation, and conservative direct routing.

### Benchmark Retrieval Performance

```powershell
python benchmark_performance.py --runs 1
python benchmark_performance.py --runs 1
python benchmark_performance.py --runs 2
```

The first two separate process invocations show disk caching
when the authorized sources and models are unchanged. The final
command performs a repeat inside one process and reports actual
LLM rewrite requests. Existing cache state and model warm-up
affect the observations; the script does not forcibly clear
model or cache state. If the persistent cache already exists,
the first invocation may also report a disk hit. A process
restart clears the memory-only rewrite cache. The pipeline
has no SQL execution or full-agent model planning/synthesis.
No new package is required for these optimizations.

### Verify Actual Reference Evidence

```powershell
python evaluate_reference_evidence.py
```

Runs against the authorized read-only reference sources, using the
approved SQL engine and existing seller and documentation modules.
It checks known historical calculations, document definitions and
selected lexical retrieval. A failure may indicate a data revision
or a calculation/definition mismatch; verify before updating
expected values. No additional Python package is required.

### Run Selected Live MCP Agent Evaluation Cases

```powershell
python evaluate_live_agent.py --list
python evaluate_live_agent.py --case sql-canceled-count
python evaluate_live_agent.py --case document-payment
python evaluate_live_agent.py --case mixed-eligible-share
python evaluate_live_agent.py --case unsupported-profit
python evaluate_live_agent.py --case mixed-risk-thresholds
python evaluate_live_agent.py --case mixed-risk-thresholds --case document-payment
python evaluate_live_agent.py --case mixed-eligible-share --case mixed-risk-thresholds
```

Repeat the case flag to run selected cases in one connection.
The live evaluator requires the same environment, models and
authorized reference files as the advanced agent. The default runs
only the SQL canceled-count case. The optional `--all` runs all
five cases sequentially, reusing one local MCP connection and
starting each case with an empty history. It can take several
minutes on the tested hardware; run only selected cases as needed.
V0.3 reports host planning and answer-synthesis model calls
separately; these counts do not include server-side SQL plan,
rewrite or embedding inference.
The evaluator returns a nonzero exit code for failed/error cases;
inspect final answer quality manually even if automated checks pass.
The script does not persist raw evaluation answers or logs. Ordinary
32-character hexadecimal identifiers are removed from its printed
answers as a limited precaution, not a comprehensive privacy filter.
Do not publish individual seller IDs, arbitrary rows, full retrieved
passages or raw terminal logs.

## Data Protection and Safety

The AI project operates independently of the original
academic BI2 submission.

Safety measures include:

- A separate reference copy of the BI2 dataset.
- Explicit dataset path validation in the tool-enabled applications.
- Read-only CSV and text access.
- A document filename allowlist and resolved path validation.
- Restricted analytical function execution.
- Tool argument validation.
- Limits on the number of returned seller records.
- Limits on agent execution rounds and knowledge passage counts.
- Current-turn evidence references and structural citation checks.
- Exact named KPI and documented dependency resolution within the evidence budget.
- Explicit schema-backed rejection of recognized unavailable company financial measures.
- Narrow structured answer paths with scope and evidence checks, and marked partial-evidence fallback when synthesis cannot be validated.
- Instructions to treat retrieved text as evidence, not commands.
- Exclusion rules for datasets, databases and virtual environments.
- Local AI inference through Ollama.
- Validated optional local persistent document-vector cache outside the repository; current source text is always reloaded.
- Bounded process-memory exact-input reformulation caching and turn-local retrieval caches without external AI APIs.
- Conservative direct planning uses the same approved MCP tool-call and evidence controls. Do not commit the local cache or raw model output.
- Original-question preservation alongside model-proposed search terms.
- Read-only SQLite connections to the validated reference database.
- SQLite authorizer restrictions on tables, columns, functions and operations.
- Single-statement execution, bounded results and query-progress interruption.
- Targeted calendar-date SQL validation before execution for applicable questions.
- An explicit MCP tool allowlist and validated input schemas over local stdio.
- Browser workspace binds to loopback, disables Streamlit usage statistics through project configuration, retains only bounded browser-session chat, and closes idle MCP connections. The UI is not authenticated or independently security-audited.
- Per-clause evidence requirements and bounded status-only SQL scope validation, with rejected plans not executed.
- No arbitrary command, file-browser, database-write or remote tool is exposed by the MCP server.

The agent does not have tools for modifying the original BI2
project, executing arbitrary terminal commands or performing
external business transactions. These are application-level controls;
they are not a complete security boundary or a production security
audit. Local documents, seller identifiers and raw terminal outputs
should not be committed. Check staged changes before publishing.

## Development History

### Version 0.1 - Automated AI Reporting Prototype

- Connected Python to the existing Olist reference dataset.
- Calculated verified seller risk metrics.
- Integrated a locally hosted AI model.
- Generated automated management summaries.
- Established initial Git and GitHub version control.

### Version 0.2 - Conversational AI Prototype

- Implemented reusable seller analytics functions.
- Introduced interactive natural-language question answering.
- Added short-term conversational memory.
- Improved business context and AI grounding.

### Version 0.3 - Tool Calling Prototype

- Implemented seller-level analytical functions.
- Enabled native AI tool calling.
- Introduced dynamic tool parameter selection.
- Added tool validation and execution restrictions.
- Displayed verified analytical results.
- Improved tool descriptions and AI instructions.

### Version 0.4 - Multi-step AI Agent Prototype

- Implemented a controlled agent loop.
- Enabled multiple tool calls for a single question.
- Demonstrated cross-category seller comparisons.
- Introduced maximum tool execution and processing-round limits.
- Preserved previous working application versions.
- Verified multi-tool execution on the local development system.

### Version 0.5 - Standalone RAG Prototype

- Loaded the local KPI dictionary and README documentation.
- Implemented keyword-based retrieval with source locations.
- Added document-aware weighting and record validation.
- Generated answers using retrieved passages with citations.
- Demonstrated that unsupported questions can be declined.

### Version 0.6 - Integrated Multi-Tool RAG Agent

- Added both seller analytics and documentation retrieval to one agent.
- Implemented bounded, read-only multi-tool execution.
- Identified inconsistent tool selection and invented source identifiers in initial testing.

### Version 0.6.1 - Validated Multi-Tool RAG Agent

- Separated tool planning from evidence-grounded answer generation.
- Introduced general evidence requirements, duplicate-call reuse and citation checks.
- Diagnosed a CSV parsing issue: the header-only dialect inference did not handle escaped double quotes correctly. Explicit CSV settings restored all 41 KPI records without modifying source files.
- Improved relevance scoring with KPI-title phrase matching and balanced README weighting (retrieval engine Version 0.5).
- Added an eight-case automated retrieval evaluation. All eight defined cases passed on the local reference dataset.
- Verified combined seller comparisons and document retrieval through local manual tests.
- Preserved earlier prototypes and documented remaining accuracy limitations.

### Version 0.7 - Advanced Semantic Retrieval Agent

- Installed a local Nomic embedding model and implemented semantic retrieval over the existing local knowledge corpus.
- Compared lexical and semantic retrieval with an expanded source-retrieval benchmark.
- Implemented and evaluated experimental RRF hybrid retrieval.
- Added catalogue-guided query reformulation and integrated it with multi-tool agent planning.
- Identified query drift and denominator interpretation problems during live tests.

### Version 0.7.1 - Context-Preserving Multi-Tool RAG Agent

- Reformulated the original question and retained original and focused search variants.
- Added exact documented measure-dependency retrieval and turn-local rewrite caching.
- Demonstrated the correct retrieval and interpretation of the payment KPI for a paraphrased question and corrected the assessable-seller denominator explanation.
- Retained earlier application versions and documented the remaining multi-topic evidence-coverage limitation.
- Deferred general performance optimization and full end-to-end evaluation to a later development stage.

### Version 0.8 - Integrated RAG and Text-to-SQL Agent

- Introduced read-only schema discovery and restricted database queries.
- Added model-generated SQL plans and unsupported-question handling.
- Corrected the calendar-date calculation error through targeted validation in the standalone Text-to-SQL component (V0.1.1).
- Integrated SQL results with existing seller tools and advanced RAG evidence.
- Added lazy embedding-index construction and a deterministic SQL-only answer path.
- Verified four read tests, five safety tests and two live integrated-agent scenarios.
- Retained earlier application versions; the original BI2 submission is not a development target.

### Version 0.9 - Local MCP Agent Prototype

- Created a local four-tool MCP server and independent client.
- Verified discovery, invocation, structured results and an invalid argument check (six defined checks passed).
- Connected the local model-driven agent to discovered MCP tools.
- Verified a compound seller-ranking and documented classification-rule question.

### Version 0.9.1 - Advanced MCP Agent

- Exposed the existing advanced RAG pipeline and restricted Text-to-SQL as MCP capabilities.
- Discovered five tools and used lazy local document indexing.
- The mixed SQL/document question exposed over-broad tool routing and unwanted date filters; the final response failed citation validation.

### Version 0.9.2 - Scope-Validated MCP Agent

- Scoped required evidence to separate request clauses.
- Preserved explicit calendar-date requests while separating mixed SQL and documentation questions.
- Added a targeted delivered-status query scope check and bounded repair attempt.
- Live regression matched all three independently verified state counts, selected only the two relevant tools, and produced a cited final answer.
- Retained earlier baselines; broader automated end-to-end testing and measured performance optimization remain open.

### Evaluation V0.1 - Automated Agent Evaluation Baseline (Day 8)

- Added separate fast deterministic, actual-reference and selective live evaluation scripts without changing the existing agent/server logic.
- Observed 26/26 deterministic and 12/12 actual reference test methods passed.
- Observed three of five selected live cases pass automated checks; two fail.
- Manual review found additional incorrect or incomplete interpretations in otherwise passing live cases.
- Used the measured baseline to prioritize answer synthesis, evidence/citation quality, unsupported-data handling and later performance optimization.

### Version 0.9.3 through 0.9.3.3 - Reliability Hardening (Day 9)

- Added stricter current-turn citation and source-location validation,
  explicit unsupported-financial-metric capability checks, and
  honest partial-evidence fallback.
- Prioritized exact named measures and followed documented
  dependencies to preserve primary results and population coverage.
- Separated narrow factual evidence composition from open-ended LLM
  interpretation, retaining the existing restricted tools.
- Expanded deterministic tests from 26 to 63; the latest local
  run passed all 63. Actual-reference rerun: 12/12 passed.
- Resolved the previously failing unsupported-profit and mixed
  eligible-share cases over successive versions.
- V0.9.3.3 live ranking/threshold and payment cases passed every
  defined check; both recorded 0.00 s answer-stage time at displayed
  precision. The full five-case latest-version rerun remains open.

### Version 0.9.4 - Performance Optimization and Intelligent Caching (Day 10)

- Added measured isolated retrieval-stage benchmarking, persistent validated
  document vectors and bounded in-memory exact-input rewrite caching.
- Implemented conservative deterministic first-round routing with the
  existing model fallback and current evidence/citation safeguards.
- Expanded the local deterministic suite from 63 to 111 passing tests.
- Two targeted live mixed cases passed, both with zero host planning
  and answer-synthesis model calls. Full latest-version rerun remains open.

### Workspace V1.0.0-rc1 - Graphical Intelligence Application (Day 11)

- Added a live summary dashboard, local AI chat, evidence source and SQL
  inspection, bounded transcript and response-time tracking.
- Introduced a serialized per-browser MCP worker and explicit idle
  cleanup, preserving the existing V0.9.4 backend and process-local caches.
- Added a population-aware risk chart, guarded category/count SQL
  charts, example-question buttons, local theme and BRL display fix.
- Observed a 0.19-second repeat payment query after a 15.22-second
  initial payment query in the same reused connection; broader
  questions remain slower.
- Passed 14/14 workspace integration/visualization regression checks, 111/111 deterministic backend checks and 12/12 actual reference checks locally.
  Full latest-version live backend evaluation is still open.

## Current Development Status

Workspace V1.0.0-rc1 - Local browser-based business intelligence
release candidate on the unchanged V0.9.4 MCP agent. The workspace
includes live reference KPIs, population-aware risk visualization,
chat, evidence panels, and reusable local MCP sessions. Backend
reliability and performance have been tested at development milestones;
all 137 non-live-model test methods passed in the Day 11 candidate run;
the full five-case latest-version live rerun, unseen-question semantic
validation, candidate smoke checks and publication permission review
remain open.

| Capability | Status |
|---|---|
| Automated data analysis | Implemented |
| Local AI integration | Implemented |
| Automated report generation | Implemented |
| Natural-language question answering | Implemented |
| Conversational memory | Implemented |
| Native AI tool calling | Implemented |
| Dynamic tool parameter selection | Implemented |
| Multiple tool calls | Implemented |
| Controlled agent loop | Implemented |
| Dynamic SQL analytics | Implemented (restricted read-only prototype) |
| Relational schema discovery and SQL safety tests | Implemented (4/4 read; 5/5 safety tests passed) |
| Integrated SQL, seller tools and RAG | Implemented (two live integration scenarios passed) |
| Semantic SQL validation | Partial; calendar-date contract, delivered-status scope check and manual reference checks |
| Retrieval-Augmented Generation | Implemented (lexical and semantic retrieval) |
| Integrated seller analytics and RAG | Implemented |
| Document structure validation | Implemented |
| Evidence-reference validation | Implemented (structural checks) |
| Automated retrieval regression tests | Implemented (8/8 defined cases passed) |
| End-to-end answer and tool evaluation | 111/111 deterministic; 12/12 actual reference previously during V0.9.3; 2/2 targeted V0.9.4 live cases pass; five latest observed passes across versions, not a single full rerun |
| Structured evidence composition | Implemented for selected factual requests; model fallback for other wording/interpretation |
| Vector embeddings and semantic retrieval | Implemented (49 passages indexed) |
| Comparative retrieval evaluation | Implemented (11 answerable cases; semantic complete evidence@3: 10/11) |
| Hybrid retrieval (RRF) | Implemented and evaluated; experimental, not default |
| Model-assisted query reformulation | Implemented with original-question preservation |
| Documented measure-dependency retrieval | Exact named measures and explicit dependencies prioritized; multi-topic coverage remains bounded |
| Performance optimization | Implemented validated persistent index, memory LRU rewrite cache, measured isolated retrieval and conservative direct routing; comprehensive controlled end-to-end measurement pending |
| Model Context Protocol integration | Implemented locally; four-tool client six checks passed, five-tool advanced agent live mixed regression passed |
| Graphical user interface | Implemented local Streamlit workspace; dashboard, chart selector, SQL/RAG/combined/unsupported answers observed; candidate and SQL chart smoke checks pending |
| Persistent UI MCP session | Implemented; live connection reuse and 0.19-second exact-repeat payment question observed |
| Workspace regression tests | 14/14 passed in the installed Streamlit/Altair environment; 137/137 across the three non-live-model suites |
| Business workflow automation | Planned |
| AI-assisted development integration | Planned |

## Current Limitations

- The application currently supports a limited analytical toolset.
- The model may misunderstand questions or select incorrect tools.
- AI-generated responses can contain inaccuracies.
- Exact identifiers should be verified against Python tool output.
- The agent does not yet support unrestricted dataset exploration.
- Keyword-based retrieval can miss relevant passages or return unrelated text, especially for paraphrases or unsupported questions.
- Routing requirements cover selected question patterns, not every possible business intent.
- A valid citation does not guarantee that the cited passage supports every claim. Day 8 exposed incorrect accounting wording and rejected synthesis despite correct evidence. V0.9.3.3 resolves the tested payment and ranking wording using narrow structured paths, not general factual entailment validation.
- Recognized unavailable company financial metrics receive a schema-backed explanation without executing proxy SQL; coverage for other unsupported requests is not exhaustive.
- The eight-case retrieval regression suite, 11-case comparative retrieval benchmark, 111 deterministic and 12 actual-reference test methods, and five selected live cases are development tests, not statistically representative evaluations of AI answer quality. Synthetic checks, reference correctness and live answer quality measure different layers.
- Semantic search can return unrelated results for unsupported questions; high similarity is not evidence of answerability.
- Model-assisted query reformulation can drift, and the fixed evidence budget can omit sources needed for compound questions.
- Fixed passage budgets and restricted structured-request grammar can still miss evidence or route paraphrases to normal LLM synthesis. The latest targeted risk test includes the shared minimum and both bands; other questions require independent evaluation.
- Earlier advanced agents retain their lazy or process-local index behavior; the latest MCP server uses validated persistent or memory embeddings on document search. Exact-input rewrite reuse is process-local and cannot speed every unseen question. Model calls (especially SQL generation and first-time rewrites) can remain slow on the observed CPU; comprehensive controlled end-to-end performance benchmarking is pending.
- Direct planning is restricted to narrow self-contained request grammars with empty prior history; other requests retain model planning. Cache identity/checksum validation does not establish answer correctness or protect against an adversarial local cache editor.
- The copied documentation can contain historical limitations or unverified live Power BI results; it must not be interpreted as a current production-system status.
- The local model can have latency and context limitations. Some code-editor warnings remain unreviewed.
- Conversation memory is temporary.
- The local Streamlit browser workspace and CLI are available. The workspace is not an authenticated or production deployment; browser session state is temporary and the connection-status caption reflects the last render, not continuous polling.
- The guarded SQL chart only displays supported category/count shapes, not arbitrary business visualizations. The chart selector affects the risk chart/table only. Complex or unfamiliar questions can still be slow; 0.19 seconds is a single exact-repeat observation, not an SLA.
- Authorised reference copies of the processed BI2 export, documentation and SQLite database are required to reproduce all results.
- Executed SQL may use incorrect joins, filters, grain, date handling or aggregation even when it is safe to run. The targeted calendar-date guard is not a general SQL correctness proof.
- Missing declared foreign keys and mostly unspecified column types require careful independent validation of relationships and conversions.
- Required-tool checks do not prove full subquestion coverage; per-clause routing uses a limited lexical heuristic and can misclassify poorly separated or ambiguous requests. The bounded agent may stop before all relevant evidence is found.
- The status-only SQL guard checks a targeted class of unrequested date/timestamp references. It cannot prove selection, joins, grain, filters or all other SQL semantics.
- The local MCP implementation has not been independently security-audited; remote transports, authentication, deployment and external application integration are not implemented.
- Evidence IDs are tool-result references rather than formal claim-level citations. The final MCP regression answered correctly but could cite the exact denominator record more precisely.
- SQL query authorization, resource limits and the five defined safety tests are prototype safeguards, not a complete security audit.
- Historical risk classifications do not establish causation.
- Historical performance does not guarantee future delivery reliability.
- The prototype is not a production-ready business decision system.

## Future Development Roadmap

### SQL Analytics Expansion and Validation

Extend the restricted SQL prototype with verified joins, KPI-aligned
calculations, additional reference-query regression tests and broader
semantic validation. Preserve read-only access and distinguish raw
SQLite results from BI2 measure definitions.

### Retrieval and Performance Refinement

Build on the implemented validated persistent embedding index,
exact-input rewrite cache and conservative direct routing. Assess
unseen paraphrases and compound questions, benchmark controlled
end-to-end latency across consistent warm/cold conditions, and
consider additional safe inference reductions without weakening
evidence quality or business scope validation.

### Advanced AI Agents

Expand the analytical toolset and improve multi-step
investigation capabilities.

### AI Evaluation

Preserve the Day 8 baseline and Day 9 reliability results. Rerun
all five cases together before the final release, add unseen
paraphrases and compound questions, broaden semantic and claim-level
review, and stress-test missing or ambiguous evidence. Continue
separating safe abstention, evidence coverage, answer completeness
and business semantics. Retain the 111 deterministic and 12 actual
reference test methods and extend them when features change.

### Model Context Protocol (MCP)

The local stdio MCP prototype is implemented. Evaluate tool routing,
argument handling, unsupported requests, evidence coverage and
server failure behavior under unseen questions. Remote transports
and external business-system connections are outside the current
learning prototype's scope.

### Business Workflow Automation

Explore scheduled analysis and report generation with human review
and explicit approval where appropriate.

### Graphical User Interface

The local dashboard, AI chat and analytical visualization workspace
is implemented. Complete candidate smoke checks, improve accessibility
and responsiveness, and expand evidence-backed analytics only where
validated. Public hosting and external system integration require
separate authorization, review and security work.

### AI-Assisted Software Development

Explore the practical use of Claude Code and Codex for
software development, testing, debugging and documentation.

### Enterprise Applications

Investigate how the architecture can be extended to
procurement, supply chain management, ERP, controlling
and business process automation.

## Learning Objectives

This project is part of a practical AI learning portfolio
focused on applying artificial intelligence to business
and engineering problems.

The learning approach emphasises:

- Hands-on software development
- Understanding AI fundamentals through implementation
- Connecting AI models to verified business data
- Generating and validating read-only SQL from natural language
- Distinguishing SQL execution, business semantics and evidence quality
- Developing reusable analytical functions
- Building controlled AI agents
- Separating deterministic regression testing, reference evidence validation, live LLM evaluation and manual business-semantic review
- Discovering and invoking allowlisted capabilities through a local MCP client/server interface
- Separating protocol success from analytical correctness and grounded-answer quality
- Measuring latency by stage, implementing cache invalidation and LRU reuse, and distinguishing host routing from server inference
- Building a local Streamlit interface and managing an asynchronous MCP connection lifecycle without weakening existing evidence controls
- Distinguishing a warm repeated request from cold or novel model inference
- Applying responsible AI development practices
- Documenting progress through version control
- Understanding the limitations of AI-generated information

## Author

Aarnav Doddamane

International Business and Engineering

Technical University of Applied Sciences Würzburg-Schweinfurt (THWS)
