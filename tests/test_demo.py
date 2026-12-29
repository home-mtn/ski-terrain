"""The demo notebook still runs, and matches the code that's in the repository."""

import json
import subprocess
import sys
import types
from pathlib import Path

import matplotlib
from demo_hill import make_demo

from ski_terrain.cli import main

DEMO = Path(__file__).parent.parent / "demo"


def test_the_demo_works_with_every_command(tmp_path, capsys):
    make_demo(tmp_path)
    for command in ("info", "runs", "export", "map"):
        out = [] if command in ("info", "runs") else ["--out", str(tmp_path / command)]
        assert main([command, "demo", "--cache-dir", str(tmp_path), "--json", *out]) == 0
        json.loads(capsys.readouterr().out)


def test_the_notebook_runs_and_its_saved_output_is_current(tmp_path, monkeypatch, capfd):
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    ipython = types.SimpleNamespace(Image=lambda path, width: Path(path).stat())  # the tests don't need Jupyter
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", ipython)

    def shell(command):
        name, *args = command.split()
        assert name == "ski-terrain"
        subprocess.run([sys.executable, "-m", "ski_terrain.cli", *args], check=True)

    scope = {"shell": shell}
    for cell in json.loads((DEMO / "demo.ipynb").read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = [f"shell({line[1:].strip()!r})\n" if line.startswith("!") else line for line in cell["source"]]
        exec("".join(lines), scope)
        sys.stdout.flush()
        saved = "".join("".join(o["text"]) for o in cell["outputs"] if o["output_type"] == "stream")
        assert capfd.readouterr().out.split() == saved.split()
