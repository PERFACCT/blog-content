# Reliable ERP Agents

This folder holds the example code for the Perfacct blog series *Building Reliable ERP Agents*, built with LangChain and LangGraph.
It follows one sales request, "Quote 4 bags of the house espresso for Brandt, usual shipper.", through three versions of a quoting agent.

## Status

Demo.
Part 1 is published: [Why AI Agents Fail Silently: A LangChain Case Study](https://www.perfacct.eu/en/blog/silent-failures-in-tool-calling-agents/).
Parts 2 and 3 are not published yet.

## Results

This is the output of `story_1_demo.py` on 2026-12-15, after the first agent saves a quote on realistic data:

```text
customer  meant C-103     saved C-101     WRONG
sku       meant ESP-1000  saved ESP-250   WRONG
shipper   meant S-2       saved S-1       WRONG
draft     system opened draft-7c1, model wrote to Q-2026-0043
exceptions raised: 0
```

## Quick start

You need [uv](https://docs.astral.sh/uv/).
You need no API key, because the language model is scripted and makes the same choices on every run.

```bash
./run.sh
```

The first run installs the pinned dependencies.
Each script asserts what it shows, so a non-zero exit means that the behaviour changed.

## Common commands

```bash
uv run python story_1_demo.py        # Part 1: correct on demo data, silently wrong on realistic data
uv run python story_2_guarded.py     # Part 2: the rebuilt agent quotes the request correctly
uv run python story_3_monday.py      # Part 3: resume after a restart, saved preference, audit log
uv run python regression_checks.py   # the failures from Parts 1 and 2 as offline checks
uv run ruff check . && uv run ruff format --check .   # lint and format check
```

## Layout

```text
reliable-erp-agents/
├── catalog.py             fictional customers, products and shippers
├── fake_model.py          the scripted chat model
├── pyproject.toml         pinned dependencies, Python 3.12 or later
├── quote_agent.py         the rebuilt agent: context, typed state, middleware, approval
├── README.md              this file
├── regression_checks.py   Part 3: the failures as offline checks
├── run.sh                 runs the stories and the checks
├── story_1_demo.py        Part 1: the first agent, on demo data and realistic data
├── story_2_guarded.py     Part 2: the same request through the rebuilt agent
├── story_3_monday.py      Part 3: Friday and Monday as two processes on SQLite
└── uv.lock                locked dependency versions
```

## Limits

- The model is scripted; to use a real model, pass any LangChain chat model to `build_agent` in `quote_agent.py`.
- Tested on 2026-12-15 with Python 3.12 and 3.14, `langchain` 1.4.6 and `langgraph-checkpoint-sqlite` 3.1.2.
- All company names, customers, products and IDs are fictional.
