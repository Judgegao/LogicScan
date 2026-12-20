from __future__ import annotations

import argparse
from datetime import datetime
import logging
from pathlib import Path
import re

from .config import load_config
from .runtime.metrics import metrics_summary


LOGGER = logging.getLogger("logicscan")


def _sanitize_log_component(value: str | None, *, fallback: str) -> str:
    text = (value or "").strip() or fallback
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text)
    text = text.strip("-._")
    return text or fallback


def _function_name_for_log(function: str | None) -> str | None:
    if not function:
        return None
    return function.split("(", 1)[0].strip() or function


def _log_stem_from_args(args: argparse.Namespace) -> str:
    address = getattr(args, "address", None) or getattr(args, "contract", None) or getattr(args, "contract_id", None)
    if not address and getattr(args, "source_path", None):
        address = Path(args.source_path).stem
    function = getattr(args, "function", None)

    if address:
        address_part = _sanitize_log_component(str(address), fallback="unknown-address")
        function_part = _sanitize_log_component(_function_name_for_log(function), fallback="all-functions")
        return f"{address_part}_{function_part}"

    command = _sanitize_log_component(str(args.command or "logicscan"), fallback="logicscan")
    return f"unknown-address_{command}"


def _print_run_metrics() -> None:
    summary = metrics_summary()
    print(f"llm_api_calls={summary['api_calls']}")
    print(f"llm_prompt_tokens={summary['prompt_tokens']}")
    print(f"llm_completion_tokens={summary['completion_tokens']}")
    print(f"llm_total_tokens={summary['total_tokens']}")
    print(f"llm_reasoning_tokens={summary['reasoning_tokens']}")
    print(f"llm_cached_tokens={summary['cached_tokens']}")
    print(f"analyzed_functions={summary['analyzed_functions']}")
    print(f"analyzed_code_lines={summary['analyzed_code_lines']}")
    print(f"analyzed_nonempty_code_lines={summary['analyzed_nonempty_code_lines']}")
    for component, item in sorted(summary["by_component"].items()):
        print(
            f"llm_{component}_calls={item['calls']} "
            f"prompt_tokens={item['prompt_tokens']} "
            f"completion_tokens={item['completion_tokens']} "
            f"total_tokens={item['total_tokens']}"
        )


def configure_logging(level: str, *, log_dir: Path, log_stem: str) -> Path:
    console_level = getattr(logging, level.upper(), logging.INFO)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    log_path = log_dir / f"{timestamp}_{log_stem}.log"

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.propagate = False
    for noisy_logger in (
        "CryticCompile",
        "crytic_compile",
        "Slither",
        "slither",
        "solc_select",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.ERROR)
    return log_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Logicscan address-first auditing pipeline")
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parent.parent, help="仓库根目录")

    sub = parser.add_subparsers(dest="command", required=True)

    extract_source = sub.add_parser("extract-source", help="按地址抓源码并用 Slither 导出函数级源码 JSON")
    extract_source.add_argument("--chain", required=True, help="链名称，例如 mainnet")
    extract_source.add_argument("--address", required=True, help="目标合约地址")
    extract_source.add_argument("--chain-id", type=int, help="显式指定 chain_id")
    extract_source.add_argument("--category", help="可选的业务类别")
    extract_source.add_argument("--function", help="只导出这个 public/external 函数，例如 transfer(address to, uint256 amount)")
    extract_source.add_argument("--output", type=Path, help="导出 JSON 路径")

    extract_local_source = sub.add_parser("extract-local-source", help="读取本地 Solidity 项目并用 Slither 导出函数级源码 JSON")
    extract_local_source.add_argument("--source-path", type=Path, required=True, help="本地 Solidity 文件或项目目录")
    extract_local_source.add_argument("--contract-id", help="报告与输出中使用的合约/项目标识，默认取路径名")
    extract_local_source.add_argument("--category", help="可选的业务类别")
    extract_local_source.add_argument("--compiler-version", help="可选；传给 solc-select 的编译器版本，例如 0.8.17")
    extract_local_source.add_argument("--function", help="只导出这个 public/external 函数，例如 Contract.transfer(address,uint256)")
    extract_local_source.add_argument("--output", type=Path, help="导出 JSON 路径")

    describe_functions = sub.add_parser("describe-functions", help="读取函数源码 JSON，调用描述模型生成函数描述 JSON")
    describe_functions.add_argument("--input", type=Path, required=True, help="extract-source 导出的 JSON 文件")
    describe_functions.add_argument("--output", type=Path, help="导出描述 JSON 路径")

    retrieve_functions = sub.add_parser("retrieve-functions", help="读取描述 JSON，执行向量检索并导出匹配结果 JSON")
    retrieve_functions.add_argument("--input", type=Path, required=True, help="describe-functions 导出的 JSON 文件")
    retrieve_functions.add_argument("--output", type=Path, help="导出检索结果 JSON 路径")
    retrieve_functions.add_argument("--top-k", type=int, help="返回的 top-k 数量，默认取 LOGICSCAN_TOP_K（5）；低于相似度阈值的候选不要，不足 k 个就有多少返回多少")
    retrieve_functions.add_argument("--category", help="可选；覆盖输入 JSON 内的 category")

    audit_functions = sub.add_parser("audit-functions", help="读取检索结果 JSON，调用 LLM 生成每函数 markdown 报告")
    audit_functions.add_argument("--input", type=Path, required=True, help="retrieve-functions 导出的 JSON 文件")
    audit_functions.add_argument(
        "--descriptions",
        type=Path,
        help="可选；显式指定 describe-functions 导出的 JSON 文件。未提供时自动推断。",
    )

    inspect_address = sub.add_parser("inspect-address", help="按地址执行 source/slither/describe/retrieve")
    inspect_address.add_argument("--chain", required=True, help="链名称，例如 mainnet")
    inspect_address.add_argument("--address", required=True, help="目标合约地址")
    inspect_address.add_argument("--chain-id", type=int, help="显式指定 chain_id")
    inspect_address.add_argument("--category", help="可选的业务类别过滤")
    inspect_address.add_argument("--function", help="只分析这个 public/external 函数")
    inspect_address.add_argument("--max-workers", type=int, help="预留参数，当前版本固定串行")

    inspect_local = sub.add_parser("inspect-local", help="对本地 Solidity 项目执行 source/slither/describe/retrieve")
    inspect_local.add_argument("--source-path", type=Path, required=True, help="本地 Solidity 文件或项目目录")
    inspect_local.add_argument("--contract-id", help="报告与输出中使用的合约/项目标识，默认取路径名")
    inspect_local.add_argument("--category", help="可选的业务类别过滤")
    inspect_local.add_argument("--compiler-version", help="可选；传给 solc-select 的编译器版本，例如 0.8.17")
    inspect_local.add_argument("--function", help="只分析这个 public/external 函数")
    inspect_local.add_argument("--max-workers", type=int, help="预留参数，当前版本固定串行")

    audit_address = sub.add_parser("audit-address", help="按地址执行完整审计并输出每函数 markdown")
    audit_address.add_argument("--chain", required=True, help="链名称，例如 mainnet")
    audit_address.add_argument("--address", required=True, help="目标合约地址")
    audit_address.add_argument("--chain-id", type=int, help="显式指定 chain_id")
    audit_address.add_argument("--category", help="可选的业务类别过滤")
    audit_address.add_argument("--function", help="只审计这个 public/external 函数")
    audit_address.add_argument("--max-workers", type=int, help="预留参数，当前版本固定串行")

    audit_local = sub.add_parser("audit-local", help="对本地 Solidity 项目执行完整审计并输出每函数 markdown")
    audit_local.add_argument("--source-path", type=Path, required=True, help="本地 Solidity 文件或项目目录")
    audit_local.add_argument("--contract-id", help="报告与输出中使用的合约/项目标识，默认取路径名")
    audit_local.add_argument("--category", help="可选的业务类别过滤")
    audit_local.add_argument("--compiler-version", help="可选；传给 solc-select 的编译器版本，例如 0.8.17")
    audit_local.add_argument("--function", help="只审计这个 public/external 函数")
    audit_local.add_argument("--max-workers", type=int, help="预留参数，当前版本固定串行")

    return parser


def _warn_workers(max_workers: int | None) -> None:
    if max_workers and max_workers > 1:
        LOGGER.warning("当前版本保留了 --max-workers 参数，但实际仍按串行执行")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(Path(args.repo_root))
    log_path = configure_logging(
        config.log_level,
        log_dir=config.log_dir,
        log_stem=_log_stem_from_args(args),
    )
    LOGGER.info("日志文件: %s", log_path)

    from .runtime.orchestrator import Orchestrator

    orchestrator = Orchestrator(config)
    try:
        if args.command == "extract-source":
            output_path = orchestrator.export_function_sources(
                chain=args.chain,
                address=args.address,
                category=args.category,
                chain_id=args.chain_id,
                target_function=args.function,
                output_path=args.output,
            )
            print(f"output={output_path}")
            return

        if args.command == "extract-local-source":
            output_path = orchestrator.export_local_function_sources(
                source_path=args.source_path,
                contract_id=args.contract_id,
                category=args.category,
                compiler_version=args.compiler_version,
                target_function=args.function,
                output_path=args.output,
            )
            print(f"output={output_path}")
            return

        if args.command == "describe-functions":
            output_path = orchestrator.export_function_descriptions(
                input_path=args.input,
                output_path=args.output,
            )
            print(f"output={output_path}")
            return

        if args.command == "retrieve-functions":
            output_path = orchestrator.export_retrieval_results(
                input_path=args.input,
                output_path=args.output,
                category=args.category,
                top_k=args.top_k,
            )
            print(f"output={output_path}")
            return

        if args.command == "audit-functions":
            result = orchestrator.audit_functions(
                input_path=args.input,
                descriptions_path=args.descriptions,
            )
            print(f"contract={result.contract.address}")
            print(f"reports={len(result.reports)}")
            for report in result.reports:
                print(f"[{report.function_name}]")
                print(f"verdict={report.verdict}")
                print(f"report_path={report.report_path}")
                print(f"trace_path={report.trace_path}")
                for match in report.matches:
                    print(
                        f"  top_match id={match.id} function={match.function_name} "
                        f"category={match.category} score={match.score:.6f}"
                    )
            _print_run_metrics()
            return

        if args.command == "inspect-address":
            _warn_workers(getattr(args, "max_workers", None))
            result = orchestrator.inspect_address(
                chain=args.chain,
                address=args.address,
                category=args.category,
                chain_id=args.chain_id,
                target_function=args.function,
            )
            print(f"contract={result.contract.address}")
            print(f"functions={len(result.inspections)}")
            for item in result.inspections:
                print(f"[{item.function.name}]")
                print(f"description={item.description.description}")
                for match in item.matches:
                    print(
                        f"  top_match id={match.id} function={match.function_name} "
                        f"category={match.category} score={match.score:.6f}"
                    )
            return

        if args.command == "inspect-local":
            _warn_workers(getattr(args, "max_workers", None))
            result = orchestrator.inspect_local_source(
                source_path=args.source_path,
                contract_id=args.contract_id,
                category=args.category,
                compiler_version=args.compiler_version,
                target_function=args.function,
            )
            print(f"contract={result.contract.address}")
            print(f"functions={len(result.inspections)}")
            for item in result.inspections:
                print(f"[{item.function.name}]")
                print(f"description={item.description.description}")
                for match in item.matches:
                    print(
                        f"  top_match id={match.id} function={match.function_name} "
                        f"category={match.category} score={match.score:.6f}"
                    )
            return

        if args.command == "audit-address":
            _warn_workers(getattr(args, "max_workers", None))
            result = orchestrator.audit_address(
                chain=args.chain,
                address=args.address,
                category=args.category,
                chain_id=args.chain_id,
                target_function=args.function,
            )
            print(f"contract={result.contract.address}")
            print(f"reports={len(result.reports)}")
            for report in result.reports:
                print(f"[{report.function_name}]")
                print(f"verdict={report.verdict}")
                print(f"report_path={report.report_path}")
                print(f"trace_path={report.trace_path}")
                for match in report.matches:
                    print(
                        f"  top_match id={match.id} function={match.function_name} "
                        f"category={match.category} score={match.score:.6f}"
                    )
            _print_run_metrics()
            return

        if args.command == "audit-local":
            _warn_workers(getattr(args, "max_workers", None))
            result = orchestrator.audit_local_source(
                source_path=args.source_path,
                contract_id=args.contract_id,
                category=args.category,
                compiler_version=args.compiler_version,
                target_function=args.function,
            )
            print(f"contract={result.contract.address}")
            print(f"reports={len(result.reports)}")
            for report in result.reports:
                print(f"[{report.function_name}]")
                print(f"verdict={report.verdict}")
                print(f"report_path={report.report_path}")
                print(f"trace_path={report.trace_path}")
                for match in report.matches:
                    print(
                        f"  top_match id={match.id} function={match.function_name} "
                        f"category={match.category} score={match.score:.6f}"
                    )
            _print_run_metrics()
            return

        raise KeyError(args.command)
    finally:
        orchestrator.close()


if __name__ == "__main__":
    main()
