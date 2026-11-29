"""SHA-pinned call-site changes; stock model code stays untouched."""
import ast
import inspect
from pathlib import Path
from textwrap import dedent


def required_rows(fit, q, origin, ordinals, b, tape):
    blocks = tuple(range(origin + k*b, origin + (k+1)*b) for k in ordinals)
    selected = fit(q, blocks)
    if (selected is None or not isinstance(selected, tuple) or len(selected) != len(blocks)*b
            or selected[0] != blocks[0].start or any(y != x+1 for x, y in zip(selected, selected[1:]))):
        raise ValueError("Whole-canvas sampler needs the complete ordered admitted span")
    tape.append((tuple(ordinals), selected))
    return selected


def native_advance(native, fit, tape, need, sha, source_sha):
    method = native.NativeArgmaxRequest._advance
    path = Path(inspect.getsourcefile(method))
    need(sha(path) == source_sha, "Native parent source drift")
    node, = ast.parse(dedent(inspect.getsource(method))).body
    replace(node.body, "pos = tuple(range(base, base + B))",
            "pos = _fit_live(q, self.origin, (self.ordinal,), B)")
    return compile_func(node, dict(vars(native), _fit_live=lambda q, origin, ordinals, b:
                                  required_rows(fit, q, origin, ordinals, b, tape)), path)


def replace(body, old, new, *, before=False):
    want = ast.dump(ast.parse(old).body[0])
    index, = (i for i, node in enumerate(body) if ast.dump(node) == want)
    body[index:index+int(not before)] = ast.parse(new).body


def compile_func(node, ns, path):
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), ns)
    return ns[node.name]


def guarded_wave(wave, decide, fit, tape, need, sha, source_sha):
    path = Path(wave.__file__)
    need(sha(path) == source_sha, "W2 parent source drift")
    node, = (n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    outer, = (n for n in node.body if isinstance(n, ast.While))
    replace(outer.body, "if not active or (may_open and not external):\n    spawn()",
            "if may_open and policy == 'active_w2' and not external:\n"
            "    if _veto_optional_open(active[0], eos, len(trace), cache):\n"
            "        may_open = False", before=True)
    replace(outer.body, "projected=active[:width]",
            "if policy != 'active_w2' or external or width != len(active):\n"
            "    raise ValueError('Only compact active W2 with native admission is supported')\n"
            "rows = _fit_live(2*b, plen, tuple(s.ordinal for s in active), b)\n"
            "projected = active[:len(rows)//b]")
    replace(outer.body, "ids = torch.cat([s.ids for s in projected] + [torch.zeros_like(active[0].ids)]*pad_slots, dim=1)",
            "columns = torch.tensor(rows, device=device, dtype=torch.int32)[None]\n"
            "ids = torch.cat([s.ids for s in projected], dim=1).index_select(1, "
            "(columns[0]-prefix.shape[1]).long())\n"
            "width = columns.numel()//b")
    match, = (n for n in ast.walk(outer) if isinstance(n, ast.keyword) and n.arg == "decoder_position_ids"
              and ast.dump(n.value) == ast.dump(ast.parse("positions(prefix.shape[1], width*b)", mode="eval").body))
    match.value = ast.Name(id="columns", ctx=ast.Load())
    return compile_func(node, dict(vars(wave), _veto_optional_open=decide,
                                  _fit_live=lambda q, origin, ordinals, b:
                                  required_rows(fit, q, origin, ordinals, b, tape)), path)
