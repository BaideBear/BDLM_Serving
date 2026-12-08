"""Formal-80 v2 code extraction and pinned execution for fixed-quality cells."""
import ast
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
import re
import sys
import textwrap


FENCE = re.compile(r"(?m)^[ \t]*(`{3,}|~{3,})[ \t]*([\w+-]*)[^\n]*\n")
BEGIN = re.compile(r"\A(?:[ \t]*\n)*[ \t]*\[(?:BEGIN|Bpython)\][ \t]*\n?")
DONE_TAIL = re.compile(r"(?m)^[ \t]*\[DONE\][ \t]*(?=$|`{3,}|~{3,})")
START = re.compile(r"(?m)^(?:async def |def |class |from |import |@)")
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def candidates(text):
    text = BEGIN.sub("", text.replace("\r\n", "\n"))
    pos, spans = 0, []
    while match := FENCE.search(text, pos):
        closing = re.compile(r"(?m)^[ \t]*" + re.escape(match[1][0]) +
                             "{" + str(len(match[1])) + r",}[^\n]*")
        end = closing.search(text, match.end())
        tail = end.start() if end else len(text)
        pos = end.end() if end else len(text)
        spans.append((match.start(), pos))
        if match[2].lower() in {"", "python", "py", "python3"}:
            candidate = BEGIN.sub("", text[match.end():tail])
            if marker := DONE_TAIL.search(candidate):
                candidate = candidate[:marker.start()]
            yield "python-fence", candidate.strip("\n")
    if spans:
        begin, chunks = 0, []
        for lo, hi in spans:
            chunks.append(text[begin:lo])
            begin = hi
        text = "\n".join((*chunks, text[begin:]))
    if match := DONE_TAIL.search(text):
        text = text[:match.start()]
    yield "plain", text.strip("\n")
    if (start := START.search(text)) and text[:start.start()].strip():
        yield "code-after-prose", text[start.start():].strip("\n")


def tree(text):
    try:
        return ast.parse(text)
    except (ValueError, SyntaxError, RecursionError):
        return None


def normalize(text, expected, prompt=None):
    fallbacks = []
    for source, candidate in candidates(text):
        if not candidate.strip():
            continue
        code = textwrap.dedent(candidate)
        parsed = tree(code)
        defined = {node.name for node in parsed.body if isinstance(node, DEFS)} if parsed else set()
        if expected & defined:
            result = "\n\n" + code if prompt is not None else code
            if prompt is None or tree(prompt + result) is not None:
                return source + "-entry-point", result
        if prompt is not None and not defined:
            for body in (candidate, textwrap.indent(code, "    ")):
                result = "\n" + body
                parsed = tree(prompt + result)
                if parsed is not None and isinstance(parsed.body[-1], DEFS):
                    original = tree(prompt).body[-1]
                    statements = parsed.body[-1].body[len(original.body):]
                    if any(not isinstance(item, (ast.Pass, ast.Expr)) for item in statements):
                        fallbacks.append((source + "-continuation", result))
                        break
        elif prompt is None and tree(code) is not None:
            fallbacks.append((source, code))
    return fallbacks[0] if fallbacks else ("unmodified", text)


def evaluate(task, rows):
    spec = spec_from_file_location("judge", f"/evalsrc/{task}.py")
    judge = module_from_spec(spec)
    spec.loader.exec_module(judge)
    if task == "humaneval":
        smoke = {"task_id": "smoke", "entry_point": "f", "prompt": "def f():\n",
                 "test": "def check(f): assert f() == 1"}
        assert judge.check_correctness(smoke, "    return 1", 3)["passed"]
        assert not judge.check_correctness(smoke, "    return 0", 3)["passed"]
    else:
        assert judge.check_correctness("assert 1 == 1", 3, 0, 0)["passed"]
        assert not judge.check_correctness("assert 1 == 0", 3, 0, 0)["passed"]

    raw_pass, audit_pass, routes, timeouts = {}, {}, Counter(), Counter()
    for i, row in enumerate(rows):
        text = row["completion"]
        if task == "humaneval":
            problem = row["problem"]
            route, code = normalize(text, {problem["entry_point"]}, problem["prompt"])

            def check(value):
                return judge.check_correctness(problem, value, 3.0)
        else:
            tests = row["tests"]
            entries = {node.func.id for line in tests for node in ast.walk(ast.parse(line))
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
            route, code = normalize(text, entries)

            def check(value):
                return judge.check_correctness(value + "\n" + "\n".join(tests), 3.0, i, 0)
        raw = check(text)
        audit = check(code) if code != text else raw
        raw_pass[row["task_id"]] = bool(raw["passed"])
        audit_pass[row["task_id"]] = bool(audit["passed"])
        routes[route] += 1
        timeouts["raw"] += raw["result"] == "timed out"
        timeouts["audit"] += audit["result"] == "timed out"
    return dict(raw=raw_pass, audit=audit_pass, routes=dict(routes), timeouts=dict(timeouts))


if __name__ == "__main__":
    task = sys.argv[1]
    if task not in {"humaneval", "mbpp"}:
        raise ValueError(task)
    print(json.dumps(evaluate(task, json.load(sys.stdin))))
