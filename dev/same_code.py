"""same_code.py FILE… : check that only comments and docstrings changed since the last commit.

For each file, the syntax tree of the working copy is compared with the committed one after removing
docstrings. Comments are not part of the tree, so "same tree" means "same code". Exit code 1 if any
file differs. Used when translating comments: the film must not change by a single pixel.
"""

import ast
import subprocess
import sys


def code_only(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def main(files):
    bad = 0
    for f in files:
        old = subprocess.run(["git", "show", f"HEAD:{f}"], capture_output=True, text=True)
        if old.returncode:
            print("not committed, skipped:", f)
            continue
        try:
            same = code_only(old.stdout.lstrip("\ufeff")) == code_only(open(f, encoding="utf-8-sig").read())
        except SyntaxError as e:
            same = False
            print("SYNTAX ERROR", f, e)
        if not same:
            bad += 1
            print("CODE CHANGED:", f)
    print(len(files), "files checked,", bad, "with code changes")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
