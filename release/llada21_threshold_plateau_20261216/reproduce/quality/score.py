"""Score one immutable first response per registered task."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path
import re
import shlex
import subprocess
import unicodedata

from protocol import checked_manifest, digest, encoded, final_box, jsonlines


ANSWER_PREFIX=re.compile(r"(?im)^\s*(?:#+\s*)?(?:(?:the\s+)?final\s+answer\s*(?:is)?|answer)\s*[:=]?\s*")
UNIT_ANNOTATION=re.compile(r"\s+\([^()]*\)(?=\s*(?:[,;]|$))")
NUMBER=re.compile(r"(?P<value>[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+)?)"
                  r"(?P<percent>\s*%)?(?:\s+[A-Za-z][\w /'’-]*)?\.?$")
MIXED=re.compile(r"(?P<integer>[+-]?\d+)\s+(?P<ratio>\d+/\d+)(?:\s+[A-Za-z][\w /'’-]*)?\.?$")
CLOCK=re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(?:([ap])\.?\s*m\.?)?$",re.I)
RATIO=re.compile(r"(\d+)\s*(?::|\bto\b)\s*(\d+)$")
LIST_DELIMITER=re.compile(r"\s*;\s*|,\s+(?:and\s+)?|\s+and\s+")


def prediction(text):
    if not text.strip():
        return "","empty"
    box=final_box(text)
    if box is not None:
        return box.strip(),"boxed"
    parts=ANSWER_PREFIX.split(text)
    if len(parts)>1:
        content=parts[-1].strip()
        if content:
            return content.splitlines()[0],"final-answer"
    closing=("", "\\]", "$$", "\\)", chr(96)*3)
    lines=[line.strip() for line in text.splitlines() if line.strip() not in closing]
    return (lines[-1],"last-line") if lines else ("","empty")


def math_prediction(text, eos):
    # Repair wrappers only. Never use the reference to select a candidate.
    normalized = re.sub(r"(?<![\w\\])\\?(?:boxed){1,2}(?=\s*\{)", r"\\boxed", text)
    guess, rule = prediction(normalized)
    if rule == "boxed":
        return guess, rule
    marker = normalized.rfind(r"\boxed{")
    if marker >= 0:
        previous = final_box(normalized[:marker])
        tail = normalized[marker + len(r"\boxed{"):].strip()
        if previous and (not tail or tail.rstrip(" $.").strip() == previous.strip()):
            return previous.strip(), "repeated-box"
        # A closing math delimiter can establish the end of an unclosed box.
        closed = re.fullmatch(r"([^\n$]+?)\s*(?:\$+|\\\]|\\\))\s*[.)]*", tail)
        if closed:
            body = closed[1].strip()
            if final_box(r"\boxed{" + body + "}") == body and not re.search(r"\\(?:d|t)?frac\{[^{}]*\}$",body):
                return body, "closed-math"
        if eos and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", tail):
            return tail, "numeric-eos"
        if rule == "final-answer" and guess.startswith("$$") and guess.strip("$ "):
            display = guess.strip("$ ")
            if display.split("=")[-1].strip().startswith(tail) and tail:
                return display, "repeated-display"
        return "", "incomplete-box"
    if rule == "final-answer" and guess in ("$$", r"\[", r"\("):
        content = ANSWER_PREFIX.split(normalized)[-1].strip()
        end = {"$$": "$$", r"\[": r"\]", r"\(": r"\)"}[guess]
        body, closing, _ = content[len(guess):].partition(end)
        if closing and "boxed" not in body and body.strip():
            return body.strip(), "display-answer"
        return "", "incomplete-display"
    return guess, rule


def answer_string(value):
    value=unicodedata.normalize("NFKC",value).casefold().replace("’","'").replace("−","-")
    value=re.sub(r"\\(?:text|mathrm|textbf)\s*\{([^{}]+)\}",r"\1",value)
    value=re.sub(r"\\[,;:! ]"," ",value)
    value=re.sub(r"\s+"," ",value)
    return value.strip(" $*_!,?:;\"'\t"+chr(96)).rstrip(".")


def numeric(value):
    s=answer_string(value).replace("\\%","%")
    s=re.sub(r"\\(?:dfrac|tfrac|frac)\{(\d+)\}\{(\d+)\}",r"\1/\2",s)
    s=re.sub(r"([+-]?)\(\s*(\d+\s*/\s*\d+)\s*\)$",r"\1\2",s)
    match=MIXED.fullmatch(s)
    if match:
        whole=int(match["integer"])
        return whole+Fraction(match["ratio"])*(-1 if match["integer"].startswith("-") else 1)
    match=NUMBER.fullmatch(s)
    if match:
        try:
            number=Fraction(match["value"].replace(",","").replace(" ",""))
            return number/100 if match["percent"] else number
        except ZeroDivisionError:
            pass
    return None


def clock_match(gold,guess):
    first=CLOCK.fullmatch(gold)
    last=CLOCK.fullmatch(guess)
    if not first or not last:
        return False
    def seconds(match):
        h,m,s,ampm=match.groups()
        hour=int(h)
        if ampm:
            hour=hour%12+(12 if ampm.lower()=="p" else 0)
        return hour*3600+int(m)*60+int(s or 0)
    return seconds(first)==seconds(last)


def ratio(text):
    match=RATIO.fullmatch(text)
    if match:
        numerator,denominator=map(int,match.groups())
        return Fraction(numerator,denominator) if denominator else None
    if "/" in text or re.match(r"\\(?:dfrac|tfrac|frac)\b",text):
        return numeric(text)
    return None


def answer_list(text):
    text=text.replace(r"\left","").replace(r"\right","").strip()
    if (text[:1],text[-1:]) in (("(",")"),("[","]")):
        text=text[1:-1]
    parts=LIST_DELIMITER.split(text)
    if len(parts)==1:
        parts=text.split(",")
    return tuple(numeric(re.sub(r"^[a-z]\s*=\s*","",part.strip())) for part in parts)


def unit_equivalent(gold, guess):
    match = re.fullmatch(r"([\d,.]+)\s*\((minutes?|hours?|seconds?|dollars?|cents?|pennies)\)",gold,re.I)
    if not match:
        return None
    value, unit = match.groups()
    expected = numeric(value)
    if expected is None:
        return None
    units = {"minute":60,"hour":3600,"second":1} if unit.lower().rstrip("s") in ("minute","hour","second") else {"dollar":100,"cent":1,"pennie":1,"penny":1}
    text = answer_string(guess).replace(r"\$","$").replace("¢"," cents")
    if guess.strip().startswith(("$",r"\$")) and not guess.strip().endswith("$") and numeric(text) is not None:
        text = text.lstrip("$") + " dollars"
    parts = re.split(r"\s+(?:and\s+)?(?=\d)",text.replace(", ", " "))
    total = Fraction(0)
    for part in parts:
        parsed = re.fullmatch(r"([\d,.]+)\s*([a-z]+)",part)
        if not parsed or numeric(parsed[1]) is None:
            return None
        name = parsed[2].rstrip("s")
        if name not in units:
            return False if name in ("hour","minute","second","dollar","cent") else None
        total += numeric(parsed[1]) * units[name]
    return total == expected * units[unit.lower().rstrip("s")]


def compare_asdiv(gold,guess,prompt):
    expected=answer_string(UNIT_ANNOTATION.sub("",gold))
    candidate=answer_string(UNIT_ANNOTATION.sub("",guess))
    if not candidate:
        return False
    ordinal = re.fullmatch(r"(\d+)(?:st|nd|rd|th)",expected)
    if ordinal and candidate == ordinal[1]:
        return True
    converted = unit_equivalent(gold, guess)
    if converted is not None:
        return converted
    if expected==candidate:
        return True
    if expected in ("yes","no"):
        return bool(re.match(rf"{expected}\b",candidate))
    if ";" in expected:
        expected_list=answer_list(expected)
        if all(value is not None for value in expected_list):
            return answer_list(candidate)==expected_list
    if re.search(r"\b(time|o'clock|a\.m\.|p\.m\.|clock)\b",prompt,re.I) and clock_match(expected,candidate):
        return True
    if re.search(r"\bratios?\b",prompt,re.I):
        expected_ratio=ratio(expected)
        if expected_ratio is not None:
            return expected_ratio==ratio(candidate)
    expected_num=numeric(expected)
    if expected_num is not None:
        return expected_num==numeric(candidate)
    def normalize(text):
        return re.sub(r"\W+"," ",re.sub(r"^(?:the|a|an)\s+","",text).replace("'","")).strip()
    return normalize(expected)==normalize(candidate)


def compare_math(gold,guess):
    if not guess:
        return False
    ordinal = re.fullmatch(r"(\d+)\s*\^\{\\(?:mathrm|text)\{(?:th|st|nd|rd)\}\}(?:\s*\\text\{\s*grade\s*\})?",guess)
    if ordinal and gold.strip().isdigit():
        return int(ordinal[1]) == int(gold)
    if unicodedata.normalize("NFKC",gold).strip(" $")==unicodedata.normalize("NFKC",guess).strip(" $"):
        return True
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    extract=[LatexExtractionConfig(),ExprExtractionConfig()]
    wrapped=lambda text:"\\boxed{"+text.strip().strip("$")+"}"
    expected=parse(wrapped(gold),extraction_config=extract,fallback_mode="no_fallback")
    actual=parse(wrapped(guess),extraction_config=extract,fallback_mode="no_fallback")
    if expected and actual:
        return bool(verify(expected,actual))
    expected_num=numeric(gold)
    return expected_num is not None and expected_num==numeric(guess)


def boxed_unit(text, guess):
    if not re.fullmatch(r"\d+(?:\.\d+)?", guess):
        return guess
    boxes = list(re.finditer(r"\\(?:boxed|fbox)\s*\{\s*" + re.escape(guess) + r"\s*\}", text))
    if not boxes:
        return guess
    box = boxes[-1]
    tail = answer_string(text[box.end():box.end()+100])
    unit = re.match(r"(dollars?|cents?|hours?|minutes?|seconds?|pennies)\b", tail)
    if unit:
        return f"{guess} {unit[1]}"
    context = text[max(0,box.start()-100):box.start()] + "\n" + text[box.end():box.end()+100]
    if re.search(r"\$" + re.escape(guess) + r"(?![\d.,]?\d|\$)", context):
        return f"{guess} dollars"
    return guess


def check(item):
    task,sample,response=item
    if task in ("math500", "minerva-algebra"):
        guess,rule=math_prediction(response["text"], response["stop"] == "eos")
    else:
        guess,rule=prediction(response["text"])
    if len(response["output_ids"]) == 2048 and rule == "last-line":
        guess,rule = "", "truncated-without-final"
    if task=="asdiv":
        if rule == "boxed" and re.search(r"\((?:dollars?|cents?|hours?|minutes?|seconds?|pennies)\)", sample["reference"], re.I):
            guess = boxed_unit(response["text"], guess)
        correct=compare_asdiv(sample["reference"],guess,sample["prompt"])
    else:
        correct=compare_math(sample["reference"],guess)
    return dict(task_id=sample["task_id"],correct=correct,prediction=guess,reference=sample["reference"],
                extraction=rule,empty=not response["text"].strip(),generated_tokens=len(response["output_ids"]),
                stop=response["stop"])


def has_entrypoint(code, name):
    import ast
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


def code_samples(manifest, answers, destination):
    from evalplus.sanitize import sanitize
    from textwrap import dedent
    with destination.open("x") as stream:
        for sample,answer in zip(manifest["samples"],answers,strict=True):
            name = sample["reference"]
            solution = sanitize(answer["text"], entrypoint=name)
            if not has_entrypoint(solution, name):
                for block in re.findall(r"^```(?:python3?|py)?[ \t]*\n(.*?)^```", answer["text"], re.M | re.S | re.I):
                    code = dedent(block)
                    if has_entrypoint(code, name):
                        solution = code
                        break
            stream.write(encoded(dict(task_id=sample["task_id"],solution=solution)).decode())


def score_math_bundle(manifest,answers,cpu_workers):
    jobs=[(manifest["task"],sample,response) for sample,response in zip(manifest["samples"],answers,strict=True)]
    if cpu_workers == 1:
        return list(map(check,jobs))
    with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        return list(pool.map(check,jobs,chunksize=16))


def archived_judge(manifest, answers):
    remote = """
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import json,sys
root=Path('/data0/gs/mixedq-n33-20261209/runs')
judge=run_path(str(root/'paper-mixedq-2b-20261213/quality-2b.py'))
sys.path.insert(0,str(judge['SCORER_DIR']))
from score_quality import code_scores
task,samples,answers=json.load(sys.stdin)
if task == 'mbpp':
    for sample in samples:
        ref = sample['reference']
        setup = ref.get('test_setup_code', '').strip()
        if setup:
            ref['test_list'] = [setup, *ref['test_list']]
if task=='ifeval':
    with TemporaryDirectory() as directory:
        result=judge['score_ifeval'](Path(directory),samples,answers)
    print(json.dumps([result['strict_task_marks'],result['loose_task_marks'],{}]))
else:
    result=code_scores(task,samples,answers)
    diagnostics = {key: result[key] for key in ('routes','timeouts','scorer_sha256')}
    print(json.dumps([result['audit'],result['raw'],diagnostics]))
"""
    task = manifest["task"]
    stripped = [dict(task_id=r["task_id"],completion=r["text"]) for r in answers]
    command = ["ssh","-o","ConnectTimeout=10","n33","/data0/gs/mixedq-n33-20261209/venv/bin/python -B -c "
               + shlex.quote(remote)]
    reply = subprocess.run(command, input=json.dumps([task,manifest["samples"],stripped]),
                           capture_output=True,text=True,timeout=1200)
    if reply.returncode:
        raise RuntimeError(reply.stderr[-1500:])
    marks,secondary,diagnostics=json.loads(reply.stdout)
    if task != "ifeval":
        assert sum(diagnostics["routes"].values()) == len(answers)
    assert set(marks)==set(secondary)=={r["task_id"] for r in answers}
    return [dict(task_id=r["task_id"],correct=marks[r["task_id"]],secondary=secondary[r["task_id"]],
                 empty=not r["text"].strip(),generated_tokens=len(r["output_ids"]),stop=r["stop"])
            for r in answers], diagnostics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--evalplus-result",type=Path)
    a=p.parse_args()
    evidence=json.loads((a.run/"quality-evidence.json").read_text())
    assert not evidence["smoke"]
    manifest=checked_manifest(a.manifest,evidence["manifest_sha256"])
    first=a.run/"first-pass.jsonl"
    assert digest(first)==evidence["outputs_sha256"]
    answers=jsonlines(first)
    assert len(answers)==evidence["count"]
    assert [r["task_id"] for r in answers]==[r["task_id"] for r in manifest["samples"]]
    if manifest["task"]=="mbppplus" and not a.evalplus_result:
        code_samples(manifest,answers,a.output)
        return
    diagnostics = {}
    if manifest["task"]=="mbppplus":
        scores=json.loads(a.evalplus_result.read_text())["eval"]
        assert set(scores)=={s["task_id"] for s in manifest["samples"]}
        metrics=[]
        for row in answers:
            records=scores[row["task_id"]]
            assert len(records)==1
            base=records[0]["base_status"]=="pass"
            plus=records[0]["plus_status"]=="pass"
            metrics.append(dict(task_id=row["task_id"],correct=base and plus,base_correct=base,
                                empty=not row["text"].strip(),generated_tokens=len(row["output_ids"]),stop=row["stop"]))
        metric="EvalPlus base+plus pass@1"
        scorer="evalplus "+version("evalplus")+" + fenced entrypoint fallback"
    elif manifest["task"] in ("ifeval","mbpp","humaneval"):
        metrics,diagnostics=archived_judge(manifest,answers)
        metric="prompt_strict" if manifest["task"]=="ifeval" else "extracted_code_tests"
        scorer="Google IFEval seed 0" if manifest["task"]=="ifeval" else "isolated code tests"
    else:
        metrics=score_math_bundle(manifest,answers,a.workers)
        metric="ASDiv normalized answer accuracy" if manifest["task"]=="asdiv" else "Math-Verify symbolic accuracy"
        scorer=("ASDiv answer normalization v4" if manifest["task"]=="asdiv"
                else "math-verify "+version("math-verify")+" + final extraction v4")
    assert len(metrics)==len(answers)
    summary=dict(evidence,scoring_metric=metric,scorer=scorer,correct=sum(r["correct"] for r in metrics),
                 total=len(metrics),empty=sum(r["empty"] for r in metrics),at_cap=sum(r["generated_tokens"]>=evidence["cap"] for r in metrics),
                 rows=metrics,judge_sha256=digest(Path(__file__)))
    if diagnostics:
        summary["code_execution"] = diagnostics
    a.output.write_bytes(encoded(summary))


if __name__=="__main__":
    main()
