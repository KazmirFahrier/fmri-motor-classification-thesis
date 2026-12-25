"""Recreate private v7 from its roster without executing downloaded code."""
import ast
import json
from pathlib import Path
import sys

from build_s1200_transfer import build


def stage(source, dest):
    notebook = json.loads(source.read_text())
    calls = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    if getattr(node.value.func, "id", None) == "run_transfer":
                        calls.append(ast.literal_eval(node.value.args[0]))
    if len(calls) != 1:
        raise ValueError("Expected one v7 run_transfer roster")
    build(dest, calls[0])
    out = dest / "transfer.ipynb"
    staged = json.loads(out.read_text())
    scripts = Path(__file__).parent
    code = "\n".join((scripts / f).read_text() for f in ("scale_control.py", "scale_hcp.py"))
    code += "\n" + "".join(staged["cells"][-1]["source"]).replace("run_transfer(", "run_scale(")
    compile(code, "scale", "exec")
    staged["cells"][-1]["source"] = code.splitlines(True)
    out.write_text(json.dumps(staged))


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
