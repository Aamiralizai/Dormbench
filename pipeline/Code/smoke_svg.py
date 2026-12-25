"""Exercise both SVG writers without requiring Inkscape or study data."""
from pathlib import Path
import runpy
import shutil
import tempfile
from unittest.mock import patch
from xml.etree import ElementTree as ET


def main():
    figures = Path(__file__).resolve().parents[1] / "Figures"
    with tempfile.TemporaryDirectory() as folder, patch("subprocess.run") as export:
        temp = Path(folder)
        for name in ["Workflow/workflow.py", "Mixtures/source/charts.py"]:
            path = temp / name
            path.parent.mkdir(parents=True)
            shutil.copyfile(figures / name, path)
            ns = runpy.run_path(str(path))
            if path.name == "charts.py":
                ns["begin"](1000)
                ns["t"](10, 40, "−0.5")
                ns["end"]("demo")
        paths = list(temp.rglob("*.svg"))
        assert len(paths) == 2 and export.call_count == 4
        for svg in paths:
            content = svg.read_text(encoding="utf-8")
            assert "−" in content
            ET.fromstring(content)


if __name__ == "__main__":
    main()
