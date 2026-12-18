"""What a skill file may contain (the kit's rules: no model, no network, no simulator-only calls, plain Python)."""
import ast

ALLOWED = set("math cmath time json re copy random itertools functools collections dataclasses typing enum statistics warnings contextlib operator "
              "numpy scipy skimage autoscript_tem_microscope_client __future__".split())
NAMES = {"eval", "exec", "compile", "open", "__import__", "globals", "breakpoint", "input"}


def lint(code, task):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as ex:
        return ["not valid Python: %s" % ex]
    bad, docs = [], set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
            docs.add(id(n.value))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += ["import %s" % a.name for a in n.names if a.name.split(".")[0] not in ALLOWED]
        elif isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").split(".")[0] not in ALLOWED):
            bad.append("import %s" % n.module)
        elif isinstance(n, ast.Name) and n.id in NAMES:
            bad.append("use of %s" % n.id)
        elif isinstance(n, ast.Attribute) and (n.attr == "get_value" or n.attr.startswith("__") and n.attr != "__name__"):
            bad.append("use of .%s" % n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and ("twin." in n.value or n.value == "get_value"):
            bad.append("simulator-only call %r" % n.value[:40])
    top = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    try:
        if ast.literal_eval(top["SKILL"]).get("task") != task:
            bad.append('SKILL["task"] is not %r' % task)
    except Exception:
        bad.append("no literal SKILL dictionary at the top level")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        bad.append("no function run at the top level")
    return sorted(set(bad))
