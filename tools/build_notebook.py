"""Gera connor.ipynb a partir de notebook/cells/.

Cada arquivo vira uma célula, na ordem alfabética do nome: .py vira célula de código e .md vira
célula de texto.

    python tools/build_notebook.py           # regenera o notebook
    python tools/build_notebook.py --check   # falha se o notebook estiver desatualizado
"""
import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebook" / "cells"
OUT = ROOT / "connor.ipynb"


def to_lines(text):
    parts = text.rstrip("\n").split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def build():
    cells = []
    for i, path in enumerate(sorted(CELLS.iterdir(), key=lambda p: p.name)):
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            ast.parse(text, filename=str(path))  # erro de sintaxe para o build aqui
            cells.append({"cell_type": "code", "id": f"cell-{i:02d}", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": to_lines(text)})
        elif path.suffix == ".md":
            cells.append({"cell_type": "markdown", "id": f"cell-{i:02d}", "metadata": {}, "source": to_lines(text)})
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4", "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="não grava; falha se o notebook estiver desatualizado")
    args = parser.parse_args()
    content = build()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != content:
            print(f"{OUT.name} está desatualizado. Rode: python tools/build_notebook.py")
            return 1
        print(f"{OUT.name} está em dia com notebook/cells/.")
        return 0
    OUT.write_text(content, encoding="utf-8", newline="\n")
    print(f"{OUT.name}: {content.count(chr(34) + 'cell_type' + chr(34))} células, {len(content) / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
