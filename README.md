# Olist AI Intelligence Assistant

## Project Overview

The Olist AI Intelligence Assistant is a locally hosted AI-powered
business intelligence application designed to analyse historical
e-commerce delivery performance and seller risk.

The project extends an existing Business Intelligence 2 (BI2)
academic project by incorporating Python, local Large Language
Models (LLMs), conversational AI, analytical tool calling and
controlled multi-step agent workflows.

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

Data reuse and redistribution remain subject to the applicable
dataset permissions and university coursework requirements.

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
rather than hardcoding their values.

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
| Python CSV module | Reading structured business data |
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

## System Architecture

```text
User Business Question
          |
          v
Python AI Application
          |
          v
Local Ollama API
          |
          v
Qwen Large Language Model
          |
          v
AI Tool Selection
          |
          v
Approved Python Analytical Functions
          |
          v
Copied Olist BI2 Reference Dataset
          |
          v
Verified Analytical Results
          |
          v
AI Interpretation and Business Response
```

The AI interprets user questions and selects available
analytical operations.

Python executes the approved functions and retrieves
verified information from the dataset.

The AI then interprets the returned results and generates
a natural-language response.

This approach separates deterministic business calculations
from probabilistic AI-generated explanations.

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
| ask_olist_agent.py | Implements a controlled multi-step AI agent loop |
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

The currently available tool is:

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

The latest prototype allows the AI to request multiple
analytical operations for a single business question.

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

The agent is limited to four tool executions and five
model-processing rounds per question.

## Example Business Questions

- How many sellers are classified as high risk?
- What percentage of assessable sellers are moderate risk?
- Why does insufficient data not necessarily indicate poor performance?
- Show the five high-risk sellers with the highest eligible order counts.
- Retrieve the top three moderate-risk sellers by eligible order count.
- Identify two insufficient-data sellers with the highest eligible order counts.
- Compare the top three high-risk sellers with the top three moderate-risk sellers.

The questions are not individually hardcoded.

The AI interprets natural-language requests and selects
appropriate analytical parameters based on the available tools.

## Installation and Setup

### Prerequisites

- Windows with PowerShell
- Python 3.13 or a compatible Python version
- Git
- Ollama
- The required Qwen model
- An authorised copy of the processed BI2 seller performance dataset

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
        |-- 03_Exports/
            |
            |-- bi2_seller_delivery_performance.csv
```

The processed dataset is stored outside the Git repository.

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

### Run the Latest Multi-step AI Agent

```powershell
python ask_olist_agent.py
```

Enter a business question in the terminal.

Type `exit` to close the interactive assistant.

## Data Protection and Safety

The AI project operates independently of the original
academic BI2 submission.

Safety measures include:

- A separate reference copy of the BI2 dataset.
- Explicit dataset path validation in the tool-enabled applications.
- Read-only CSV access.
- Restricted analytical function execution.
- Tool argument validation.
- Limits on the number of returned seller records.
- Limits on agent execution rounds.
- Exclusion rules for datasets, databases and virtual environments.
- Local AI inference through Ollama.

The agent does not have tools for modifying the original BI2
project, executing arbitrary terminal commands or performing
external business transactions.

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

## Current Development Status

Version 0.4 - Working Multi-step AI Agent Prototype.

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
| Retrieval-Augmented Generation | Planned |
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
- Conversation memory is temporary.
- The application currently uses a local command-line interface.
- The original processed BI2 export is required to reproduce results.
- Historical risk classifications do not establish causation.
- Historical performance does not guarantee future delivery reliability.
- The prototype is not a production-ready business decision system.

## Future Development Roadmap

### Dynamic SQL Analytics

Introduce controlled, read-only SQL queries to support
more flexible business analysis.

### Retrieval-Augmented Generation (RAG)

Enable the assistant to retrieve relevant KPI definitions,
business rules and documentation.

### Advanced AI Agents

Expand the analytical toolset and improve multi-step
investigation capabilities.

### AI Evaluation

Develop systematic testing for factual accuracy, tool selection,
business-rule adherence and reliable analytical outputs.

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
