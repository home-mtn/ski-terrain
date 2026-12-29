"""The commands and the demo notebook work, on a synthetic hill so that nothing is downloaded."""

import json
import subprocess
import sys
import types
from pathlib import Path

import matplotlib
from synthetic_hill import make_demo

from ski_terrain.cli import main

NOTEBOOK = Path(__file__).parent.parent / "demo" / "whiteface.ipynb"


def test_every_command_works_on_a_fetched_area(tmp_path, capsys):
    make_demo(tmp_path)
    for command in ("info", "runs", "export", "map"):
        out = [] if command in ("info", "runs") else ["--out", str(tmp_path / command)]
        assert main([command, "demo", "--cache-dir", str(tmp_path), "--json", *out]) == 0
        json.loads(capsys.readouterr().out)


def test_the_notebook_runs(tmp_path, monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SKI_TERRAIN_CACHE_DIR", raising=False)
    ipython = types.SimpleNamespace(Image=lambda path, width: Path(path).stat())  # the tests don't need Jupyter
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", ipython)

    def shell(command):
        name, *args = command.split()
        assert name == "ski-terrain"
        if args[0] == "fetch":  # check the command, and use the synthetic hill in place of the download
            args.append("--dry-run")
            make_demo("cache", res=4.0, name=args[1])
        subprocess.run([sys.executable, "-m", "ski_terrain.cli", *args], check=True)

    scope = {"shell": shell}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] or "print" not in "".join(cell["source"]), "save the notebook with its output"
            lines = [f"shell({line[1:].strip()!r})\n" if line.startswith("!") else line for line in cell["source"]]
            exec("".join(lines), scope)
