"""Transforme un texte decoupe par "#%%" (code) et "#%% md" (texte) en notebook."""
import json
import re


def ecrire_notebook(source, chemin):
    cellules = []
    for m in re.finditer(r"^#%%( md)?\n(.*?)(?=^#%%|\Z)", source, re.M | re.S):
        c = {"cell_type": "markdown" if m[1] else "code", "id": f"c{len(cellules)}", "metadata": {},
             "source": m[2].strip().splitlines(keepends=True)}
        if not m[1]:
            c |= {"execution_count": None, "outputs": []}
        cellules.append(c)
    nb = {"cells": cellules, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    chemin.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(chemin.name, len(cellules), "cellules")
