"""Run the README quick start so the documented example cannot drift."""
import pathlib
import re

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"


def quickstart_code():
    section = README.read_text(encoding="utf-8").split("## Quick start", 1)[1]
    return re.search(r"```python\n(.*?)```", section, re.S).group(1)


def test_readme_quickstart_runs(capsys):
    exec(compile(quickstart_code(), str(README), "exec"), {"__name__": "__main__"})
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split()[:2] for line in lines] == [
        ["RVM", "EM"], ["RVM", "DD"], ["RVM", "SSBL"], ["SVR", "eps"]]
    for line in lines:
        rmse = float(line.split("RMSE")[1].split()[0])
        assert rmse < 0.1  # noise sd is 0.1; the noise-free sinc has sd ~0.3
