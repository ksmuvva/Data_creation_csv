# AI Data Generation Agent - Project Plan

## Executive Summary

Build a CLI-based AI agent that generates structured CSV data from natural language prompts. The agent will support both OpenAI and Claude (Anthropic) as LLM providers, featuring sophisticated reasoning, planning, and self-reflection capabilities.

---

## 1. Requirements

### 1.1 Functional Requirements

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-01 | Accept natural language prompts via CLI | Must Have |
| FR-02 | Generate structured CSV data based on prompts | Must Have |
| FR-03 | Support both OpenAI and Claude LLM providers | Must Have |
| FR-04 | Implement agent reasoning with step-by-step thinking | Must Have |
| FR-05 | Self-reflection loop to validate and improve output | Must Have |
| FR-06 | Support custom data schemas/column definitions | Should Have |
| FR-07 | Configurable row count for data generation | Must Have |
| FR-08 | Export to CSV file with custom naming | Must Have |
| FR-09 | Progress indicators for long-running generations | Should Have |
| FR-10 | Retry logic with exponential backoff for API failures | Must Have |

### 1.2 Non-Functional Requirements

| ID | Requirement | Priority |
|----|-------------|----------|
| NFR-01 | Response time < 30s for datasets up to 100 rows | Should Have |
| NFR-02 | Support for environment-based configuration | Must Have |
| NFR-03 | Graceful error handling with meaningful messages | Must Have |
| NFR-04 | Extensible architecture for future providers | Should Have |
| NFR-05 | Logging for debugging and audit trails | Should Have |

### 1.3 Technical Requirements

- Python 3.10+
- Cross-platform compatibility (Linux, macOS, Windows)
- Minimal dependencies
- Type hints throughout codebase
- Structured output validation

---

## 2. Framework Selection Analysis

### 2.1 Candidates Evaluated

| Framework | Multi-Provider | Agent Patterns | Self-Reflection | Learning Curve | Production Ready |
|-----------|---------------|----------------|-----------------|----------------|------------------|
| **LangGraph** | Yes | Excellent | Built-in | Steep | Yes |
| **CrewAI** | Yes | Role-based | Yes | Medium | Yes |
| **OpenAI Agents SDK** | 100+ LLMs | Handoffs | Custom | Low | New |
| **PydanticAI** | Yes | Basic | Custom | Low | Yes |
| **Agno (Phidata)** | Yes | Teams | Yes | Low | Yes |

### 2.2 Recommendation: **LangGraph + PydanticAI Hybrid**

**Primary Framework: LangGraph**

Rationale:
1. **Best for complex workflows** - Our agent needs planning → generation → validation → reflection loops
2. **Explicit state management** - Perfect for self-reflection and iterative improvement
3. **Multi-provider support** - First-class support for OpenAI and Anthropic via LangChain
4. **Graph-based architecture** - Natural fit for agent → subagent patterns
5. **Production proven** - Most mature option with excellent debugging tools

**Secondary: PydanticAI for output validation**

Rationale:
1. Type-safe structured outputs (critical for CSV generation)
2. Schema validation ensures data consistency
3. Reduces parsing errors in generated data

### 2.3 Alternative Consideration: CrewAI

If you prefer a simpler role-based approach:
- Easier to set up collaborative agents (Planner, Generator, Validator)
- Less control over execution flow
- Good for rapid prototyping

---

## 3. Agent Architecture

### 3.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLI Interface                            │
│                    (Click/Typer Framework)                       │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Orchestrator Agent                            │
│              (Main Agent - Manages Workflow)                     │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  State: prompt, schema, data, validation_result, iter   │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
         │              │                │              │
         ▼              ▼                ▼              ▼
    ┌─────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
    │ Planner │   │Generator │   │Validator │   │Reflector │
    │SubAgent │   │SubAgent  │   │SubAgent  │   │SubAgent  │
    └─────────┘   └──────────┘   └──────────┘   └──────────┘
         │              │                │              │
         └──────────────┴────────────────┴──────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      LLM Provider Layer                          │
│         ┌─────────────────┐    ┌─────────────────┐              │
│         │     OpenAI      │    │     Claude      │              │
│         │  (GPT-4/4o)     │    │ (Claude 3.5+)   │              │
│         └─────────────────┘    └─────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Agent Descriptions

#### 3.2.1 Orchestrator Agent (Main)
**Role:** Coordinates the entire workflow and manages state transitions

**Responsibilities:**
- Parse user prompt and extract intent
- Manage workflow state (LangGraph StateGraph)
- Decide routing between subagents
- Handle max iteration limits for reflection loops
- Final output formatting and export

#### 3.2.2 Planner SubAgent
**Role:** Analyzes prompt and creates data generation plan

**Responsibilities:**
- Extract data schema from natural language
- Identify column names, types, and constraints
- Determine row count requirements
- Create generation strategy (random, sequential, realistic)

**Reasoning Pattern:**
```
1. What type of data is being requested?
2. What columns/fields are implied or explicit?
3. What data types should each column have?
4. Are there any relationships between columns?
5. What makes this data "realistic"?
```

#### 3.2.3 Generator SubAgent
**Role:** Creates the actual data based on the plan

**Responsibilities:**
- Generate data rows following the schema
- Ensure data consistency and realism
- Handle large dataset generation in batches
- Apply any specified constraints

#### 3.2.4 Validator SubAgent
**Role:** Validates generated data against requirements

**Responsibilities:**
- Check schema compliance
- Validate data types
- Check for anomalies/inconsistencies
- Verify row count
- Assess data quality and realism

**Validation Checks:**
```
1. Schema compliance (all columns present)
2. Data type consistency
3. No null/empty values (unless specified)
4. Realistic value ranges
5. Internal consistency (e.g., birth_date < hire_date)
```

#### 3.2.5 Reflector SubAgent
**Role:** Improves data based on validation feedback

**Responsibilities:**
- Analyze validation failures
- Propose specific fixes
- Regenerate problematic rows
- Decide if another iteration is needed

**Self-Reflection Loop:**
```
1. What issues were identified?
2. What caused these issues?
3. How can they be fixed?
4. Is the fix sufficient or do we need another pass?
5. Are we making progress or stuck in a loop?
```

### 3.3 Workflow State Machine

```
                    ┌───────────────┐
                    │     START     │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │   PLANNING    │
                    │   (Planner)   │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  GENERATING   │
                    │  (Generator)  │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  VALIDATING   │
                    │  (Validator)  │
                    └───────┬───────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
              ▼                           ▼
     ┌─────────────┐             ┌─────────────────┐
     │   PASSED    │             │     FAILED      │
     └──────┬──────┘             └────────┬────────┘
            │                             │
            │                             ▼
            │                    ┌─────────────────┐
            │                    │   REFLECTING    │
            │                    │   (Reflector)   │
            │                    └────────┬────────┘
            │                             │
            │               ┌─────────────┴─────────────┐
            │               │                           │
            │               ▼                           ▼
            │      ┌─────────────┐            ┌─────────────────┐
            │      │ iter < max  │            │  iter >= max    │
            │      └──────┬──────┘            └────────┬────────┘
            │             │                            │
            │             │ (loop back)                │
            │             └──────► GENERATING          │
            │                                          │
            ▼                                          ▼
     ┌───────────────┐                        ┌───────────────┐
     │   EXPORTING   │                        │  BEST EFFORT  │
     │   (Success)   │                        │   EXPORTING   │
     └───────┬───────┘                        └───────┬───────┘
             │                                        │
             └────────────────┬───────────────────────┘
                              │
                              ▼
                       ┌───────────┐
                       │    END    │
                       └───────────┘
```

---

## 4. Project Structure

```
Data_creation_csv/
├── README.md
├── PLAN.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── main.py                    # CLI entry point
│   ├── config.py                  # Configuration management
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── orchestrator.py        # Main orchestrator agent
│   │   ├── planner.py             # Planning subagent
│   │   ├── generator.py           # Data generation subagent
│   │   ├── validator.py           # Validation subagent
│   │   └── reflector.py           # Self-reflection subagent
│   │
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py                # Abstract LLM provider
│   │   ├── openai_provider.py     # OpenAI implementation
│   │   └── claude_provider.py     # Claude implementation
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── state.py               # LangGraph state definitions
│   │   └── data.py                # Pydantic models for data
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── csv_writer.py          # CSV export tool
│   │   └── data_tools.py          # Data manipulation tools
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py             # Logging configuration
│       └── retry.py               # Retry logic with backoff
│
├── tests/
│   ├── __init__.py
│   ├── test_agents/
│   ├── test_providers/
│   └── test_integration/
│
└── examples/
    ├── simple_generation.py
    └── complex_schema.py
```

---

## 5. CLI Interface Design

### 5.1 Commands

```bash
# Basic generation
datagen generate "Create 100 rows of customer data with name, email, age, and purchase_amount"

# With provider selection
datagen generate "..." --provider openai
datagen generate "..." --provider claude

# With custom output
datagen generate "..." --output customers.csv --rows 500

# With schema file
datagen generate "..." --schema schema.json

# Interactive mode
datagen interactive

# Configuration
datagen config set provider claude
datagen config set model gpt-4o
```

### 5.2 Example Session

```
$ datagen generate "Generate 50 rows of employee data including name, department, salary, hire_date, and performance_rating"

🤖 AI Data Generation Agent v1.0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📋 Planning...
   ├─ Extracted columns: name, department, salary, hire_date, performance_rating
   ├─ Identified types: str, str, float, date, float
   └─ Strategy: Generate realistic corporate employee data

⚙️  Generating 50 rows...
   ├─ Progress: ████████████████████████████████ 100%
   └─ Generated 50 rows

✓ Validating...
   ├─ Schema compliance: ✓
   ├─ Data types: ✓
   ├─ Value ranges: ⚠ 2 issues found
   └─ Status: Needs improvement

🔄 Reflecting (iteration 1/3)...
   ├─ Issue: salary values unrealistic for some departments
   ├─ Fix: Adjusting salary ranges by department
   └─ Regenerating 2 affected rows...

✓ Validating...
   ├─ Schema compliance: ✓
   ├─ Data types: ✓
   ├─ Value ranges: ✓
   └─ Status: PASSED

💾 Exporting to employees.csv
   └─ Success! Saved 50 rows to employees.csv

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✨ Complete in 12.3s (2 iterations)
```

---

## 6. Self-Reflection Loop Design

### 6.1 Reflection Prompt Template

```python
REFLECTION_PROMPT = """
You are a data quality expert reviewing generated CSV data.

## Original Request
{original_prompt}

## Generated Data Sample
{data_sample}

## Validation Results
{validation_results}

## Your Task
Analyze the issues and provide:

1. **Issue Analysis**: What specifically went wrong?
2. **Root Cause**: Why did this happen?
3. **Proposed Fix**: Concrete steps to fix each issue
4. **Confidence**: How confident are you this fix will work? (1-10)
5. **Continue**: Should we do another iteration? (yes/no with reason)

Respond in structured JSON format.
"""
```

### 6.2 Iteration Control

```python
MAX_ITERATIONS = 3
CONFIDENCE_THRESHOLD = 7  # Skip if confidence >= 7

def should_continue_reflection(state: AgentState) -> bool:
    if state.iteration >= MAX_ITERATIONS:
        return False
    if state.validation_passed:
        return False
    if state.reflector_confidence >= CONFIDENCE_THRESHOLD:
        return False
    if not state.making_progress():  # Stuck detection
        return False
    return True
```

---

## 7. Multi-Provider Implementation

### 7.1 Provider Abstraction

```python
from abc import ABC, abstractmethod
from typing import TypeVar, Generic

T = TypeVar('T')

class LLMProvider(ABC, Generic[T]):
    """Abstract base class for LLM providers"""

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text completion"""
        pass

    @abstractmethod
    async def generate_structured(self, prompt: str, schema: type[T]) -> T:
        """Generate structured output matching schema"""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get the current model name"""
        pass
```

### 7.2 Provider Configuration

```python
# .env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Default provider and model
DEFAULT_PROVIDER=claude
OPENAI_MODEL=gpt-4o
CLAUDE_MODEL=claude-sonnet-4-20250514
```

---

## 8. Implementation Phases

### Phase 1: Foundation (Core Infrastructure)
- [ ] Project setup with dependencies
- [ ] Configuration management
- [ ] LLM provider abstraction
- [ ] OpenAI and Claude provider implementations
- [ ] Basic CLI structure

### Phase 2: Agent Core (Main Agent System)
- [ ] LangGraph state definition
- [ ] Orchestrator agent
- [ ] Planner subagent
- [ ] Generator subagent
- [ ] Basic workflow without reflection

### Phase 3: Validation & Reflection (Quality Loop)
- [ ] Validator subagent
- [ ] Reflector subagent
- [ ] Self-reflection loop
- [ ] Iteration control
- [ ] Progress tracking

### Phase 4: Polish & Production (Ready for Use)
- [ ] Enhanced CLI with rich output
- [ ] CSV export with formatting options
- [ ] Error handling and retry logic
- [ ] Logging and debugging
- [ ] Unit and integration tests

---

## 9. Dependencies

```txt
# requirements.txt

# Core Agent Framework
langgraph>=0.2.0
langchain>=0.3.0
langchain-openai>=0.2.0
langchain-anthropic>=0.2.0

# Structured Output & Validation
pydantic>=2.0.0
pydantic-ai>=0.0.10

# CLI Framework
typer>=0.12.0
rich>=13.0.0

# Utilities
python-dotenv>=1.0.0
tenacity>=8.0.0  # Retry logic

# Data Handling
pandas>=2.0.0

# Development
pytest>=8.0.0
pytest-asyncio>=0.23.0
black>=24.0.0
ruff>=0.4.0
mypy>=1.0.0
```

---

## 10. Risk Assessment

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|------------|
| LLM rate limits | High | Medium | Implement retry with backoff, batch requests |
| Inconsistent LLM outputs | Medium | High | Strong prompts, output validation, reflection |
| Large dataset memory issues | Medium | Low | Streaming generation, batch processing |
| Provider API changes | Low | Low | Abstraction layer, version pinning |
| Infinite reflection loops | High | Medium | Max iteration limit, progress detection |

---

## 11. Success Criteria

- [ ] Generate valid CSV from natural language prompts
- [ ] Successfully switch between OpenAI and Claude providers
- [ ] Self-reflection improves data quality measurably
- [ ] Handle 1000+ row generations efficiently
- [ ] CLI provides clear feedback and progress
- [ ] 90%+ test coverage on core logic

---

## Next Steps

1. **Review this plan** - Confirm the architecture and framework choice
2. **Set up the project** - Initialize with dependencies
3. **Implement Phase 1** - Core infrastructure
4. **Iterate** - Build remaining phases incrementally

---

*Document created: 2026-01-02*
*Last updated: 2026-01-02*
