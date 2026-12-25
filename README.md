# Olist AI Intelligence Assistant

## Project Overview

A local AI-powered supply chain analytics prototype that
extends an existing Business Intelligence project using
the Brazilian Olist e-commerce dataset.

## Business Objective

Transform historical seller delivery performance data
into actionable management insights using Python and
a locally hosted Large Language Model.

## Technology Stack

- Python
- Ollama
- Qwen3 4B
- Requests
- REST API
- Git and GitHub
- Visual Studio Code

## Current Features

- CSV dataset inspection
- Seller delivery risk analysis
- Automated KPI calculations
- Local LLM integration
- AI-generated management summaries
- Evidence-grounded prompt engineering

## Data Source

The project uses a local copy of processed Olist data
from an existing university BI2 project.

Required file relative to the project folder:

../../02_Datasets/Olist_BI2_Reference/03_Exports/bi2_seller_delivery_performance.csv

Datasets and academic submission files are not included
in this repository.

## Running the Application

With the virtual environment activated, install dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure Ollama is running and the following model is installed:

qwen3:4b-instruct-2507-q4_K_M

Run the data analysis:

```bash
python inspect_data.py
```

Generate the AI management report:

```bash
python ai_summary.py
```

## Current Limitations

- Uses historical seller delivery data.
- Supports a predefined management report.
- AI recommendations require human validation.
- Risk classifications do not establish seller responsibility.

## Development Status

Version 0.1 - Initial working prototype.

## Author

Aarnav Doddamane
International Business and Engineering, THWS
