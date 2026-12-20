#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Source code extraction tool
===========================
Extracts the full source code for each function from a JSON file, including all nested calls.

Usage:
    python extract_source_code.py <json_file_path>

Output:
    Returns a JSON-formatted list of function source code records.
"""

import hashlib
import json
import os
import re
import sys
from typing import List, Dict, Any, Set, Union


def extract_all_source_code_recursive(call_item: Dict[str, Any], visited: Set[str] = None) -> List[str]:
    """
    Recursively extract all source code, including nested calls.

    Args:
        call_item: Call item dictionary.
        visited: Set of visited calls used to avoid circular references.

    Returns:
        List of source code snippets.
    """
    if visited is None:
        visited = set()

    all_code = []

    # Add the source code for the current call.
    if "source_code" in call_item and call_item["source_code"]:
        all_code.append(call_item["source_code"])

    # Recursively process nested calls.
    if "calls" in call_item and call_item["calls"]:
        for nested_call in call_item["calls"]:
            # Avoid circular references.
            call_key = f"{nested_call.get('contract', '')}.{nested_call.get('function', '')}"
            if call_key not in visited:
                visited.add(call_key)
                nested_code = extract_all_source_code_recursive(nested_call, visited)
                all_code.extend(nested_code)

    return all_code


def extract_function_source_code(function_data: Dict[str, Any]) -> str:
    """
    Extract the full source code for a single function.

    Args:
        function_data: Function data dictionary.

    Returns:
        Full source code string.
    """
    all_code_parts = []

    # 0. Definitions the chain uses (state variables, structs/enums, events, custom errors)
    all_code_parts.extend(function_data.get("definitions") or [])

    # 1. Add target function source code
    if "target_source" in function_data and function_data["target_source"]:
        all_code_parts.append(function_data["target_source"])

    # 2. Process modifier source code
    if "modifiers" in function_data and function_data["modifiers"]:
        for modifier_code in function_data["modifiers"]:
            if "source_code" in modifier_code and modifier_code["source_code"]:
                all_code_parts.append(modifier_code["source_code"])

            # Recursively extract nested calls in modifiers
            if "calls" in modifier_code and modifier_code["calls"]:
                nested_code = extract_all_source_code_recursive(modifier_code)
                all_code_parts.extend(nested_code)

    # 3. Process call chain source code
    if "call_chain" in function_data and function_data["call_chain"]:
        for call_item in function_data["call_chain"]:
            # Recursively extract all nested calls
            nested_code = extract_all_source_code_recursive(call_item)
            all_code_parts.extend(nested_code)

    # The same function is reached through several branches (modifiers, nested calls). Keep each
    # snippet once, in order; deduplicating whole snippets keeps bodies and indentation intact.
    seen = set()
    unique_parts = []
    for part in all_code_parts:
        key = re.sub(r"\s+", "", part)
        if key and key not in seen:
            seen.add(key)
            unique_parts.append(part)
    return "\n\n".join(unique_parts)


def _normalize_definition(definition: str) -> str:
    """A definition with what does not change its meaning taken out: comments, initializer and
    constant values, mapping key/value names (0.8.18+), whitespace."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", definition, flags=re.S)
    if not re.match(r"\s*(struct|enum)\b", text):
        text = re.split(r"=(?!>)", text, maxsplit=1)[0]
    text = re.sub(r"([\w.\[\]]+)\s+(?!payable\b)\w+\s*(?==>)", r"\1", text)
    text = re.sub(r"(=>\s*[\w.\[\]]+)\s+(?!payable\b)\w+\s*\)", r"\1)", text)
    return re.sub(r"\s+", "", text).rstrip(";")


def call_chain_hash(function_data: Dict[str, Any]) -> str:
    """source_hash for dedup: the chain's code (whitespace removed) plus its normalized definitions,
    sorted so their order in the files does not matter."""
    code = re.sub(r"\s+", "", extract_function_source_code({**function_data, "definitions": []}))
    definitions = sorted(_normalize_definition(d) for d in function_data.get("definitions") or [])
    return hashlib.sha1("\n".join([code, *definitions]).encode("utf-8")).hexdigest()


def _load_call_chain(json_source: Union[str, os.PathLike, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(json_source, (str, os.PathLike)):
        with open(json_source, "r", encoding="utf-8") as f:
            return json.load(f)

    if isinstance(json_source, dict):
        return json_source

    raise TypeError(
        "json_source must be a file path or dict, got "
        f"{type(json_source).__name__}"
    )


def extract_all_functions_source_code(json_source: Union[str, os.PathLike, Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Extract the full source code for all functions from a JSON file.

    Args:
        json_file_path: JSON file path.

    Returns:
        List of dictionaries containing function names and source code.
    """
    try:
        data = _load_call_chain(json_source)

        # Validate the data structure.
        if "successful_functions" not in data:
            raise ValueError("JSON文件中没有找到 'successful_functions' 字段")

        functions = data["successful_functions"]
        if not isinstance(functions, list):
            raise ValueError("'successful_functions' 字段不是列表格式")

        # Extract source code for each function.
        result = []
        for function_data in functions:
            if not isinstance(function_data, dict):
                continue

            function_name = function_data.get("function_name", "unknown")
            function_source_code = extract_function_source_code(function_data)

            result.append({
                "function_name": function_name,
                "function_source_code": function_source_code
            })

        return result

    except FileNotFoundError:
        raise FileNotFoundError(f"文件不存在: {json_source}")
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON文件格式错误: {e}")
    except Exception as e:
        raise Exception(f"提取源代码时发生错误: {e}")


def main():
    """
    Main function.
    """
    if len(sys.argv) != 2:
        print("使用方法: python extract_source_code.py <json_file_path>")
        print("示例: python extract_source_code.py output/Dexs/0x9b7777d419ebade7afdd2d9e146548fddcc92d0d.json")
        sys.exit(1)

    json_file_path = sys.argv[1]

    # Check whether the file exists.
    if not os.path.exists(json_file_path):
        print(f"错误: 文件不存在 - {json_file_path}")
        sys.exit(1)

    try:
        # Extract source code.
        result = extract_all_functions_source_code(json_file_path)

        # Output the result.
        output_json = json.dumps(result, ensure_ascii=False, indent=2)
        print(output_json)

        # Create the output directory.
        output_dir = "extracted_source_code"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Generate the output filename.
        input_filename = os.path.basename(json_file_path)
        output_filename = input_filename.replace(".json", "_source_code.json")
        output_file = os.path.join(output_dir, output_filename)

        # Save to file.
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(output_json)

        print(f"\n源代码已保存到: {output_file}")
        print(f"成功提取 {len(result)} 个函数的源代码")

    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
