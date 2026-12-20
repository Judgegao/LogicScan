"""LLM functional summary + BSL for one call chain (moved from the LogicMiner project's ollama_api.py).

LogicScan's query side (LogicChecker/agents/describe_agent.py) keeps an identical copy of SYSTEM_PROMPT: query and
reference descriptions must come from the same prompt.
"""
import hashlib
import logging
import sys
from pathlib import Path

import requests

from bsl import bsl_error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from LogicChecker.config import describe_endpoint, load_env  # noqa: E402

load_env()
# Same settings as the query side (LOGICSCAN_DESCRIBE_* in .env)
DESCRIBE = describe_endpoint()

MAX_REPAIR_ROUNDS = 4

# Shared across threads: a bare requests.post opens a new TLS connection per request, and OpenSSL 3 re-parses the CA
# bundle for each one (at 32 workers that lock contention took ~12 CPU cores)
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))

SYSTEM_PROMPT = """You are an expert Solidity auditor. Given one public function of a smart contract together with its internal call chain, output exactly two lines and nothing else: line 1 is the functional summary (Part 1), line 2 is the BSL statement (Part 2).

## Input
The code lists, in order: the definitions the call chain uses, the entry function, then the modifiers and functions it calls. Definitions are there to explain names; they are not steps to describe. A call into another contract shows only that contract's declaration: describe the call by its name and arguments, and do not assume what happens inside it.

## Part 1: Functional summary
Summarize what the function does in one line "<Business action>: <effect>.", at most 40 words.
- <Business action>: 2-5 words naming the specific operation (e.g. "Buy tokens with ETH", not "Swap tokens").
- <effect>: what the call chain does: which assets or state change, whose they are, and where they go. Leave out what the code does not show.
Use generic DeFi terms, not names from the code, token symbols or numbers, and describe only what the code does. Do not mention checks, permissions or emitted events; checks belong to Part 2.
Examples:
Deposit tokens: moves the caller's tokens into the vault and mints receipt shares to the recipient at the current share price, increasing total assets and total shares.
Set reward rate: updates the rate at which the staking pool distributes reward tokens to stakers.

## Part 2: BSL
List every check in the call chain: require, assert, revert, and if-conditions that revert (custom errors and assembly reverts included) or return early from the entry function, also inside modifiers. Skip overflow, underflow and cast checks (SafeMath, SafeCast) and call-success checks (require(success), if (!success) revert, require(to.send(...)), require(token.transfer(...)), SafeERC20).
Write one line, without code fences, quotes or explanations: order(check [attribute, ...], action), meaning the action takes effect only if the attributes hold.
Rules:
1. One attribute per check, in source order; never add a check the code does not show. With no checks, write order(check [], action).
2. Write attributes and actions in lowercase snake_case (setTreasury -> set_treasury). Name attributes <subject>_<relation>[_<object>], e.g. caller_is_owner, amount_gt_zero, balance_ge_amount, recipient_nonzero, not_paused, signature_valid.
3. action is the core business operation of the entry function, preferably one of: transfer, approve, mint, burn, deposit, withdraw, borrow, repay, liquidate, swap, add_liquidity, remove_liquidity, stake, unstake, claim_reward, flash_loan, propose, vote, execute, set_parameter, transfer_ownership, grant_role, revoke_role, pause, unpause, upgrade. Use another verb only if none fits.
4. Write exactly one ordering. Judge each check in the call chain by the paths that reach the core operation:
   - all of them run it: write it;
   - only some run it (in an if or else branch, or a function called only there, on a path that still reaches the operation): write it too, as a plain attribute;
   - none run it (it is only on paths that return, revert or do something else instead): leave it out.
   A check after the operation in the same call counts too, since its failure reverts the operation.
Example: order(check [sender_nonzero, amount_gt_zero, amount_le_max_tx], transfer)

## Output example
Withdraw collateral: burns the caller's collateral receipt tokens and sends the underlying asset to the recipient, reducing the caller's collateral position.
order(check [balance_ge_amount, health_factor_valid], burn)"""

# Frozen 2026-10-27 for the full run (tests/test_describe_agent.py pins it). Changing the prompt makes every stored
# description stale: bump the pinned value only together with a full re-run.
PROMPT_VERSION = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]

logger = logging.getLogger(__name__)


class ChatManager:
    """One conversation: the BSL repair rounds see the first reply."""

    def __init__(self, model=DESCRIBE.model, system_prompt=SYSTEM_PROMPT):
        if not DESCRIBE.api_key:
            raise RuntimeError("LOGICSCAN_DESCRIBE_API_KEY is not set")
        self.model = model
        self.messages = [{"role": "system", "content": system_prompt}]

    def add_message(self, role, content):
        self.messages.append({"role": role, "content": content})

    def chat(self, user_message):
        """Send user message and get reply (with conversation history). Raises on API failure."""
        self.add_message("user", user_message)
        body = {"model": self.model, "messages": self.messages, "temperature": 0, "stream": False}
        if "api.deepseek.com" in DESCRIBE.base_url:
            # DeepSeek thinking is on by default and ignores temperature. Measured on 150 call chains (2026-10-27):
            # ~23x the output tokens and ~5x the cost for a small gain (check order, slightly fewer missed checks).
            body["thinking"] = {"type": "disabled"}
        response = SESSION.post(
            f"{DESCRIBE.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {DESCRIBE.api_key}"},
            json=body,
            timeout=300,
        )
        response.raise_for_status()
        result = response.json()
        assistant_reply = (result["choices"][0]["message"].get("content") or "").strip()
        if not assistant_reply:
            raise RuntimeError(f"Empty reply from {self.model}")
        usage = result.get("usage", {})
        logger.info(
            "usage: cache_hit=%s cache_miss=%s completion=%s",
            usage.get("prompt_cache_hit_tokens"),
            usage.get("prompt_cache_miss_tokens"),
            usage.get("completion_tokens"),
        )
        self.add_message("assistant", assistant_reply)
        return assistant_reply



def describe_function(function_name, source_code):
    """One request for the summary (first line) and the BSL (last line), then syntax-only repairs.
    Returns (description, dsl); dsl is None if it still fails to parse after MAX_REPAIR_ROUNDS repairs."""
    chat_manager = ChatManager()
    # All fixed instructions live in SYSTEM_PROMPT
    prompt = f"""Entry function: {function_name}
Call chain:
```solidity
{source_code}
```"""
    lines = [line.strip() for line in chat_manager.chat(prompt).splitlines() if line.strip()]
    description, dsl = lines[0], lines[-1]
    error = bsl_error(dsl)
    for _ in range(MAX_REPAIR_ROUNDS):
        if error is None:
            break
        repair_prompt = f"""The BSL statement you generated failed syntax validation.
Error: {error[:500]}
Invalid statement: {dsl}
Fix only the syntax so that it is exactly one order(check [attribute, ...], action). Keep the same checks in the same order and the same action; change only their formatting. Output only the corrected BSL statement."""
        dsl = chat_manager.chat(repair_prompt)
        error = bsl_error(dsl)
    if error is not None:
        logger.warning(f"{function_name}: BSL still invalid after {MAX_REPAIR_ROUNDS} repairs: {dsl!r}")
        return description, None
    return description, dsl

