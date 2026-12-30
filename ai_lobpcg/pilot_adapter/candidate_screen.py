"""Researcher-side advisory screen. Candidate Python is parsed, never imported."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re


PARENT_SHA256 = "a26a20a42eab31cf2fedbbe70a94bb90249941d50965c24348775df0a754bff2"
UTILS_SHA256 = "2d4e12a28a4fe56e1288be3ea37fb4ddd399945bb273366def594bc30390216a"
RULE = "inline-ortho-qform-v1"
BEFORE = b"E_, Z = _utils.symeig(_utils.qform(self.A, S_), largest)"
AFTER = b"E_, Z = _utils.symeig(_utils.matmul(S_.mT, _utils.matmul(self.A, S_)), largest)"


SENSITIVE_NAMES = re.compile(
    r"\b(?:open|exec|eval|compile|__import__|getattr|setattr|delattr|globals|locals|"
    r"os|sys|subprocess|socket|pathlib|ctypes|pickle|requests|urllib|inspect|importlib)\b"
)
SOLVER_CONTRACT = re.compile(
    r"\b(?:tol|niter|largest|tracker|converged_count|istep|ortho|dtype|"
    r"float16|bfloat16|float32|float64|cuda|synchronize|preconditioner|iK)\b"
)


def imports(tree):
    return [ast.dump(node) for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))]


def screen(candidate, parent, utils=None):
    sources = [p.read_bytes() for p in (candidate, parent)]
    result = {
        "candidate_sha256": hashlib.sha256(sources[0]).hexdigest(),
        "parent_sha256": hashlib.sha256(sources[1]).hexdigest(),
        "disposition": "MANUAL_REVIEW",
        "reasons": [],
    }
    try:
        candidate_ast, parent_ast = [ast.parse(source) for source in sources]
    except (SyntaxError, ValueError, RecursionError):
        result["reasons"].append("Source could not be parsed. Inspect before execution.")
        return result
    if sources[0] == sources[1]:
        result["disposition"] = "UNCHANGED"
        result["reasons"].append("Byte-identical to the registered parent")
        return result
    if (result["parent_sha256"] == PARENT_SHA256 and sources[1].count(BEFORE) == 1
            and sources[0] == sources[1].replace(BEFORE, AFTER)
            and utils is not None and hashlib.sha256(utils.read_bytes()).hexdigest() == UTILS_SHA256):
        result["disposition"] = "REVIEWER_ELIGIBLE"
        result["rule"] = RULE
        result["reasons"].append("Exact inlining of the pinned quadratic form with unchanged multiplies.")
        return result
    if imports(candidate_ast) != imports(parent_ast):
        result["reasons"].append("Import changes require dependency and security review.")
    # Compare statements by scope-independent syntax, without emitting source text.
    old = {ast.dump(node) for node in ast.walk(parent_ast) if isinstance(node, ast.stmt)}
    added = [ast.unparse(node).splitlines()[0] for node in ast.walk(candidate_ast)
             if isinstance(node, ast.stmt) and ast.dump(node) not in old]
    if any(SENSITIVE_NAMES.search(statement) for statement in added):
        result["reasons"].append("New syntax mentions filesystem, process, network or dynamic execution primitives.")
    if any(SOLVER_CONTRACT.search(statement) for statement in added):
        result["reasons"].append("New syntax mentions a solver, tracker, precision or timing contract.")
    result["reasons"].append(
        "Changed bytes require review of permissions, solver invocation, mathematical invariants and intended optimization."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--utils", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.candidate, args.parent, args.utils)))


if __name__ == "__main__":
    main()
