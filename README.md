# AI Data Generation Agent

Generate structured CSV data from natural language prompts using AI agents with self-reflection capabilities.

## Features

- **Natural Language Prompts**: Describe your data in plain English
- **Multi-Provider Support**: Works with both OpenAI (GPT-4) and Claude (Anthropic)
- **Agent Architecture**: Planning, Generation, Validation, and Reflection subagents
- **Self-Reflection Loop**: Automatically improves data quality through iterative refinement
- **CLI Interface**: Easy-to-use command line tool

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Data_creation_csv

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e .
```

### Configuration

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```env
OPENAI_API_KEY=sk-your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
DEFAULT_PROVIDER=claude
```

### Usage

```bash
# Basic generation
datagen generate "Create 100 rows of customer data with name, email, age, and purchase_amount"

# Specify provider
datagen generate "..." --provider openai

# Custom row count and output
datagen generate "..." --rows 500 --output customers.csv

# Show configuration
datagen config-show

# Verbose mode
datagen generate "..." --verbose
```

## Architecture

```
Orchestrator (LangGraph)
    ├── Planner Agent    → Analyzes prompt, creates schema
    ├── Generator Agent  → Creates data following schema
    ├── Validator Agent  → Validates data quality
    └── Reflector Agent  → Self-reflection for improvements
```

See [PLAN.md](PLAN.md) for detailed architecture documentation.

## Requirements

- Python 3.10+
- OpenAI API key and/or Anthropic API key

## License

MIT
