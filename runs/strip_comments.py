import ast
import io
import re
import sys
import tokenize


def strip(src):
    tree = ast.parse(src)
    doc_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                doc_lines.update(range(body[0].lineno, body[0].end_lineno + 1))

    lines = src.splitlines(keepends=True)
    comment_cols = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            comment_cols[tok.start[0]] = tok.start[1]

    out = []
    for i, line in enumerate(lines, 1):
        if i in doc_lines:
            continue
        if i in comment_cols:
            code = line[:comment_cols[i]].rstrip()
            if not code:
                continue
            line = code + "\n"
        out.append(line.rstrip() + "\n")
    text = "".join(out).lstrip("\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with open(path) as f:
            src = f.read()
        new = strip(src)
        with open(path, "w") as f:
            f.write(new)
        print(path, len(src.splitlines()), "->", len(new.splitlines()), "lines")
