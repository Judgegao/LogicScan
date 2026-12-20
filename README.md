# LogicScan

LogicScan is a lightweight pipeline for smart contract logic analysis. The workflow is split into four explicit stages:

1. `extract-source`
   Fetch contract source code from chain data via Etherscan + Slither and export function-level context JSON.
2. `describe-functions`
   Read the extracted function JSON and use the description model (`LOGICSCAN_DESCRIBE_MODEL`, with the same prompt as the reference corpus) to generate a one-sentence functional summary for each function.
3. `retrieve-functions`
   Read the description JSON, embed each summary with `intfloat/e5-large-v2` through OpenRouter, and retrieve reference call chains from `data/sourcify_call_chains.db` via `data/sourcify_e5_large_v2_faiss/`.
4. `audit-functions`
   Read the retrieval JSON and call the remote LLM to generate one markdown report per function.

`audit-address` and `audit-local` run all four stages in one command.

## Project Layout

- `LogicChecker/`
  Main application code (the four stages and the CLI).
- `LogicMiner/`
  Scripts that build the reference corpus: function descriptions, BSL, and the FAISS index.
- `datasets/`
  Evaluation samples: `DeFiHacks/` (70 positive, 495 negative), `web3bugs/` (140 positive, 190 negative), and `RealWorld400/`. Each `function-code/` folder holds the call-chain code audited for every sample.
- `prompt_set/`
  Audit prompt templates; `v1/` and `v2/` are selected with `LOGICSCAN_PROMPT_VERSION`.
- `tools/run_four_steps.sh`
  Runs the four stages one after another for one contract address.
- `data/sourcify_call_chains.db`
  Reference call chains with their summaries and BSL (`descriptions`, one per `source_hash`).
- `data/sourcify_e5_large_v2_faiss/`
  FAISS index of the summaries, one vector per `source_hash` (built by `LogicMiner/embed_descriptions.py`).
- `debug_runs/`
  Intermediate exported artifacts.
- `reports/`
  Final markdown reports.

## Artifact Data

The `data/` directory is not in the repository. Download it from the
[GitHub Release page](https://github.com/Judgegao/LogicScan/releases/tag/artifact-data-v1.0).

## Installation

LogicScan needs Python 3.12. Install the dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Slither compiles contracts with `solc`; the required compiler versions are installed through `solc-select`.

## Environment Setup

Copy the example file:

```bash
cp .env.example .env
```

Every model name and API endpoint is read from `.env`, by both `LogicChecker` and the `LogicMiner` scripts. A setting left out falls back to the value shown in `.env.example`.

Required API keys:

- `ETHERSCAN_API_KEY` (fetching on-chain source; not needed for local projects)
- `OPENAI_API_KEY` (audit model)
- `OPENROUTER_API_KEY` (query embeddings; also used by the default description model)

The audit model uses an OpenAI-compatible API. The default example points to OpenAI:

- `OPENAI_BASE_URL=https://api.openai.com/v1`
- `OPENAI_MODEL=gpt-5`
- `OPENAI_CONFIRM_MODEL=gpt-5`
- `OPENAI_REASONING_EFFORT=high`

Any other OpenAI-compatible provider works by changing `OPENAI_BASE_URL` and `OPENAI_MODEL`.

Default description model:

- `LOGICSCAN_DESCRIBE_BASE_URL=https://openrouter.ai/api/v1`
- `LOGICSCAN_DESCRIBE_MODEL=openai/gpt-oss-20b`
- `LOGICSCAN_DESCRIBE_API_KEY` (any OpenAI-compatible endpoint; with OpenRouter it falls back to `OPENROUTER_API_KEY`)

The LogicMiner reference corpus was described with `deepseek-flash`. A different description model also works, but query and reference descriptions may differ more in wording, which can lower retrieval scores.

Default retrieval configuration:

- `LOGICSCAN_CONTRACT_DATASET_DB=./data/sourcify_call_chains.db`
- `LOGICSCAN_RETRIEVAL_INDEX_DIR=./data/sourcify_e5_large_v2_faiss`
- `LOGICSCAN_RETRIEVAL_MODEL=intfloat/e5-large-v2`
- `OPENROUTER_BASE_URL=https://openrouter.ai/api/v1`
- `LOGICSCAN_TOP_K=5`
- `LOGICSCAN_RETRIEVAL_MIN_SIMILARITY=0.80`

Retrieval takes the cosine-ranked top `LOGICSCAN_TOP_K` reference call chains from the same Solidity version line (and business category, if known) with scores of at least `LOGICSCAN_RETRIEVAL_MIN_SIMILARITY`, fewer if fewer pass.

To rebuild the FAISS description index:

```bash
python3 LogicMiner/embed_descriptions.py   # data/sourcify_call_chains.db -> data/sourcify_e5_large_v2_faiss
```

The released index uses E5-large-v2 rather than the paper's E5-Mistral model.

## Commands

Audit a deployed contract in one step:

```bash
python3 logicscan.py audit-address \
  --chain mainnet \
  --address 0x...
```

Audit a local Solidity project in one step:

```bash
python3 logicscan.py audit-local \
  --source-path /path/to/solidity/project \
  --contract-id 2021-04-vader
```

Both accept `--function` to audit only one public/external function, and `--category` to restrict retrieval to one business category. `inspect-address` and `inspect-local` take the same arguments and stop after retrieval.

The stages can also be run one at a time.

Export function-level source contexts:

```bash
python3 logicscan.py extract-source \
  --chain mainnet \
  --address 0x...
```

Export function-level contexts from a local Solidity project:

```bash
python3 logicscan.py extract-local-source \
  --source-path /path/to/solidity/project \
  --contract-id 2021-04-vader
```

Export only one vulnerable public/external function:

```bash
python3 logicscan.py extract-source \
  --chain ethereum \
  --address 0x... \
  --function "transfer(address to, uint256 amount)"
```

Generate function descriptions:

```bash
python3 logicscan.py describe-functions \
  --input debug_runs/extract_source/mainnet/0x....json
```

Run retrieval:

```bash
python3 logicscan.py retrieve-functions \
  --input debug_runs/describe_functions/xxx__descriptions.json
```

Override category or top-k if needed:

```bash
python3 logicscan.py retrieve-functions \
  --input debug_runs/describe_functions/xxx__descriptions.json \
  --category NFT \
  --top-k 5
```

Run the final audit stage:

```bash
python3 logicscan.py audit-functions \
  --input debug_runs/retrieve_functions/xxx__retrieval_results.json
```

If the description file cannot be inferred automatically, pass it explicitly:

```bash
python3 logicscan.py audit-functions \
  --input debug_runs/retrieve_functions/xxx__retrieval_results.json \
  --descriptions debug_runs/describe_functions/xxx__descriptions.json
```

## Output Paths

- Stage 1 output:
  `debug_runs/extract_source/<chain>/<address>.json`
- Stage 2 output:
  `debug_runs/describe_functions/<input_stem>__descriptions.json`
- Stage 3 output:
  `debug_runs/retrieve_functions/<input_stem>__retrieval_results.json`
- Stage 4 output:
  `reports/<chain>/<contract_address>/<function_name>__<timestamp>__report.md`, plus a `__trace.md` file with the same stem that records the audit steps

## Entry Points

```bash
python3 logicscan.py --help
python3 -m LogicChecker --help
```
