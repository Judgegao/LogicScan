from __future__ import annotations

import logging

import requests

from ..config import AppConfig
from ..runtime.models import FunctionDescription, OnchainContract, TargetFunction


LOGGER = logging.getLogger("logicscan.describe")

# Keep identical to SYSTEM_PROMPT in LogicMiner/describe.py: query and reference descriptions must come from the same prompt.
# The reply has two lines (summary, BSL); retrieval uses only the summary.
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


class DescribeAgent:
    role = "DescribeAgent"

    def __init__(self, config: AppConfig):
        self.config = config

    def run(self, contract: OnchainContract, function: TargetFunction) -> FunctionDescription:
        if not self.config.describe_api_key:
            raise RuntimeError("缺少描述模型的 API key（LOGICSCAN_DESCRIBE_API_KEY），无法生成函数描述")
        LOGGER.info(
            "DescribeAgent 开始: address=%s function=%s signature=%s context_chars=%s model=%s",
            contract.address,
            function.name,
            function.signature,
            len(function.context_source),
            self.config.describe_model,
        )

        prompt = f"""Entry function: {function.name}
Call chain:
```solidity
{function.context_source}
```"""
        LOGGER.debug(
            "DescribeAgent 请求: address=%s function=%s model=%s user_prompt=\n%s",
            contract.address,
            function.name,
            self.config.describe_model,
            prompt,
        )

        body: dict[str, object] = {
            "model": self.config.describe_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "stream": False,
        }
        if "api.deepseek.com" in self.config.describe_base_url:
            body["thinking"] = {"type": "disabled"}
        response = requests.post(
            f"{self.config.describe_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.config.describe_api_key}"},
            json=body,
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") or []
        if payload.get("error") or not choices:
            raise RuntimeError(f"{function.name} 描述模型未返回有效候选回答")
        content = choices[0].get("message", {}).get("content") or ""
        description = next((line.strip() for line in content.splitlines() if line.strip()), "")
        if not description:
            raise RuntimeError(f"{function.name} 未获得有效描述")
        LOGGER.debug(
            "DescribeAgent 原始输出: address=%s function=%s payload=%s",
            contract.address,
            function.name,
            payload,
        )
        LOGGER.info(
            "DescribeAgent 完成: function=%s summary=%s",
            function.name,
            description,
        )
        return FunctionDescription(function_name=function.name, description=description)
