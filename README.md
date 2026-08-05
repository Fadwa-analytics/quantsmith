# FinSight — AI-Powered S&P 500 Data Exploration

FinSight is a **coding agent** that answers natural-language questions about
S&P 500 stocks. You ask something in plain English — *"What was Exxon's worst
drawdown, and is it correlated with Xcel Energy?"* — and the agent plans, writes
Python that runs in a secure sandbox, composes financial tools, and explains the
result in words, tables, and charts.

Built for the **Open Avenues Build Fellowship — AI-Powered Data Exploration**.

---

## What it does

- **Natural-language Q&A over real market data** — 10 years of daily prices for
  S&P 500 companies (2015–2025).
- **A coding agent, not a fixed pipeline.** The agent writes and executes small
  Python snippets that *compose* tools, so it can answer questions no single
  pre-built tool covers (the ReAct + programmatic-tool-calling pattern from the
  workshops).
- **Finance-specific analytics** as first-class tools: daily/cumulative returns,
  simple & exponential moving averages, annualized volatility (rolling or
  whole-period), maximum drawdown, Sharpe ratio, return correlation between
  tickers, and normalized multi-stock growth comparison.
- **Multi-table joins** — join prices to a sectors table for sector-level
  analysis (e.g. "highest average volatility by sector").
- **Conversational memory** — ask follow-up questions that refer back to earlier
  turns.
- **A review pass** — after drafting an answer, a second LLM call checks it is
  grounded in the computed results before returning it.

## How this goes beyond the in-class agent

This project intentionally extends the workshop demo rather than copying it:

1. **Domain-specific derived-metric tools.** The in-class agent had generic
   filter/group/plot primitives. FinSight adds a finance metric layer (returns,
   volatility, drawdown, Sharpe, correlation) — quantities that don't exist as
   raw columns and must be *derived*, which is exactly where a coding agent
   earns its keep.
2. **A smarter sandbox.** The in-class demo blocked *all* imports, so the agent
   repeatedly emitted `import numpy` and failed. FinSight **pre-injects pandas
   and numpy** into the execution namespace and states this in the system
   prompt, while still blocking the dangerous surface (file I/O, `os`/`sys`,
   networking, `eval`/`exec`, dunder escapes). This removes the most common
   failure mode from the class demo.
3. **A review/robustness pass** layered on top of the ReAct loop.
4. **A real, messy dataset** with a non-trivial 3-row header that the loader
   handles cleanly.

## Architecture

Six core pieces (mirroring the workshop's clean agent design):

| Component | File | Responsibility |
|-----------|------|----------------|
| `Agent` | `finsight/agent/agent.py` | Owns the ReAct loop + review pass |
| `CodeStep` / `ReviewResult` | `finsight/agent/schemas.py` | Structured LLM outputs (plan + code; review verdict) |
| `LLM` / `OpenAILLM` | `finsight/agent/llm.py` | OpenAI structured-outputs wrapper |
| `Memory` | `finsight/agent/memory.py` | Conversation history (last-K + running summary) |
| `Environment` | `finsight/agent/environment.py` | Session state (tables/artifacts/workspace) + runs code |
| `Sandbox` | `finsight/agent/sandbox.py` | AST-checked, restricted code execution |
| Tools | `finsight/tools/core.py`, `finsight/tools/finance.py` | The actions the agent can compose |

The agent only *decides* what code to run; the environment *executes* it.

## Setup

Requires Python 3.10+.

```bash
git clone <your-repo-url>
cd finsight
pip install -r requirements.txt
```

Set your OpenAI API key (the agent uses it to plan and review):

```bash
export OPENAI_API_KEY="sk-..."
```

> In the Fellowship JupyterHub environment the key is already provided as an
> environment variable, so you can skip this step there.

## How to run

**Option A — Jupyter notebook (recommended for the demo):**

```bash
jupyter notebook demo.ipynb
```

Run the cells top to bottom. It loads the data, (optionally) runs the offline
smoke test, builds the agent, and asks several example questions with full
step-by-step traces.

**Option B — from Python / a script:**

```python
from finsight import load_all, Environment, OpenAILLM, Agent

agent = Agent(OpenAILLM(), Environment(load_all("data")))
print(agent.run("What's the max drawdown of XOM, and when did it bottom?").answer)
```

**Option C — offline smoke test (no API key, no cost):**

```bash
python smoke_test.py
```

This verifies data loading, tool composition, joins, and the sandbox's security
blocks without calling the LLM. Run it first to confirm the plumbing works.

## Dataset

**S&P 500 Stocks – Daily Historical Data (10 Years)** from Kaggle:
<https://www.kaggle.com/datasets/innacampo/s-and-p-500-stocks-daily-historical-data-10-years>

- One CSV per ticker (e.g. `XOM.csv`), daily bars from Dec 2015 to Dec 2025.
- Columns after the 3-row header: `Date, Close, High, Low, Open, Volume`. The
  `Close` values are already split/dividend adjusted (used for returns).
- **This repo ships with 10 sample tickers** (W–Z range) in `data/prices/` so it
  runs out of the box. To use all ~500 companies, download the dataset from
  Kaggle and drop every `*.csv` into `data/prices/`, then extend
  `data/sectors.csv` with the additional tickers (the loader picks them up
  automatically).
- `data/sectors.csv` is a small bundled mapping (Ticker → Company / Sector /
  SubIndustry) that enables the join-based, sector-level queries.

## Example questions to try

- "What was ExxonMobil's annualized volatility and worst drawdown?"
- "Compare the growth of XOM, XEL and ZTS from a $100 starting investment."
- "Which sector has the highest average volatility?"
- "Is Exxon correlated with Xcel Energy? What's Exxon's Sharpe ratio at a 4% risk-free rate?"
- "Show a 50-day moving average for that stock." *(follow-up — uses memory)*

## Project layout

```
finsight/
├── data/
│   ├── prices/           # per-ticker CSVs (10 samples included)
│   └── sectors.csv       # ticker -> sector mapping (for joins)
├── finsight/
│   ├── agent/            # Agent, LLM, Memory, Environment, Sandbox, schemas, prompts
│   ├── tools/            # core.py (generic) + finance.py (domain metrics)
│   └── data/loader.py    # CSV loader (handles the 3-row header)
├── demo.ipynb            # interaction surface
├── smoke_test.py         # offline plumbing check (no API calls)
├── requirements.txt
└── README.md
```

## Notes & limitations

- The sandbox is defense-in-depth for running on your own machine, not a hardened
  multi-tenant jail. For stronger isolation, use RestrictedPython, a container,
  or a service like E2B (discussed in the workshops).
- LLM outputs are non-deterministic; `temperature=0.0` keeps them fairly stable,
  but exact wording and step choices can vary between runs.
