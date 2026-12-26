# Olist AI Intelligence Assistant

**Current application:** Version 0.6.1 - Validated Multi-Tool RAG Agent

**Retrieval engine:** Version 0.5 - Enhanced Relevance Ranking

**Development status:** Local, read-only learning prototype

## Project Overview

The Olist AI Intelligence Assistant is a locally hosted AI-powered
business intelligence application designed to analyse historical
e-commerce delivery performance and seller risk.

The project extends an existing Business Intelligence 2 (BI2)
academic project by incorporating Python, local Large Language
Models (LLMs), conversational AI, analytical tool calling,
Retrieval-Augmented Generation (RAG) and controlled multi-step
agent workflows.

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
- Reduce unsupported AI-generated conclusions.
- Establish a foundation for enterprise AI applications.

## Dataset

The project uses processed seller delivery performance data
derived from the Brazilian E-Commerce Public Dataset by Olist.

The current application uses the following processed CSV file:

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
| Requests | Communicating with the local AI API |
| JSON | Structured data exchange |
| Ollama | Running the AI model locally |
| Qwen3 | Natural-language understanding and AI responses |
| Git | Local version control |
| GitHub | Source-code repository and portfolio |
| Visual Studio Code | Development environment |

## Local AI Model

The application currently uses:

`qwen3:4b-instruct-2507-q4_K_M`

The model runs locally through Ollama.

The Python application communicates with the model using
the local API endpoint:

`http://localhost:11434/api/chat`

The current implementation does not require a paid external
AI API or a cloud-hosted language model.

## System Architecture (Version 0.6.1)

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
This is lexical retrieval; vector embeddings and semantic search
are not yet implemented.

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
- Which parts of the reference documentation support a particular business interpretation?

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
- An authorised copy of the processed BI2 seller performance dataset
- Authorised local copies of the KPI dictionary and README documentation for RAG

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
        |-- 03_Exports/
            |
            |-- bi2_seller_delivery_performance.csv
```

The processed dataset and reference documents are stored outside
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

Alternatively, the virtual environment's Python interpreter
can be used directly if PowerShell activation is unavailable.

### Download the Local AI Model

If the model has not already been downloaded:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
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

### Run the Latest Integrated Multi-Tool RAG Agent (Version 0.6.1)

```powershell
python ask_olist_agent_rag.py
```

The latest agent uses the local model for planning and answer
creation. Its requested context window is 8,192 tokens, so
responses can be slower than earlier prototypes on CPU hardware.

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
- Instructions to treat retrieved text as evidence, not commands.
- Exclusion rules for datasets, databases and virtual environments.
- Local AI inference through Ollama.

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

## Current Development Status

Version 0.6.1 - Working local multi-tool RAG prototype with an initial retrieval regression benchmark.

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
| Dynamic SQL analytics | Planned |
| Retrieval-Augmented Generation | Implemented (lexical retrieval) |
| Integrated seller analytics and RAG | Implemented |
| Document structure validation | Implemented |
| Evidence-reference validation | Implemented (structural checks) |
| Automated retrieval regression tests | Implemented (8/8 defined cases passed) |
| End-to-end answer and tool evaluation | Partial; manual tests performed |
| Vector embeddings and semantic retrieval | Planned |
| Model Context Protocol integration | Planned |
| Graphical user interface | Planned |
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
- A valid citation does not guarantee that the cited passage supports every claim; numbers may be omitted and interpretations may be incorrect.
- The eight retrieval tests are an initial local regression benchmark, not a statistically representative evaluation of AI answer quality.
- The copied documentation can contain historical limitations or unverified live Power BI results; it must not be interpreted as a current production-system status.
- The local model can have latency and context limitations. Some code-editor warnings remain unreviewed.
- Conversation memory is temporary.
- The application currently uses a local command-line interface.
- Authorised reference copies of the processed BI2 export and documentation are required to reproduce results.
- Historical risk classifications do not establish causation.
- Historical performance does not guarantee future delivery reliability.
- The prototype is not a production-ready business decision system.

## Future Development Roadmap

### Dynamic SQL Analytics

Introduce controlled, read-only SQL queries to support
more flexible business analysis.

### Semantic and Hybrid Retrieval

Extend the existing keyword-based RAG implementation with
vector embeddings and semantic retrieval, and compare the methods
against regression tests and unseen question paraphrases.

### Advanced AI Agents

Expand the analytical toolset and improve multi-step
investigation capabilities.

### AI Evaluation

Expand the initial retrieval regression suite with tool-selection
and end-to-end answer evaluation, including unseen questions,
claim-level evidence support, numerical completeness, unsupported
requests and business-rule adherence.

### Model Context Protocol (MCP)

Explore standardised integration between AI applications,
business data sources and external tools.

### Graphical User Interface

Develop an interactive application interface containing
business metrics, chat functionality and analytical visualisations.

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
- Developing reusable analytical functions
- Building controlled AI agents
- Applying responsible AI development practices
- Documenting progress through version control
- Understanding the limitations of AI-generated information

## Author

Aarnav Doddamane

International Business and Engineering

Technical University of Applied Sciences Würzburg-Schweinfurt (THWS)
