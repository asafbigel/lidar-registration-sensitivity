import json, subprocess, sys
from pathlib import Path

d = Path(sys.argv[1])
s = json.loads((d / "summary.json").read_text())
pages = subprocess.check_output(
    ["pdftotext", "-layout", str(d / "report.pdf"), "-"], text=True
).split("\f")
pages = [p for p in pages if p.strip()]
if s.get("layout") == "course":
    text = " ".join(" ".join(pages).split())
    for heading in [
        *s["sections"],
        "Registration Recovery vs. Solver Convergence",
        "Changing the evaluation tolerance",
        "Distinct-mode margin",
        "Preparation, descriptor and solver time",
        "Excluding the shared calibration scan",
    ]:
        assert heading.lower() in text.lower(), heading
else:
    assert len(pages) == len(s["chapters"]) + 2, (len(pages), len(s["chapters"]))
assert all(len(p) > 160 for p in pages)
for i, k in enumerate(s["chapters"]):
    assert (
        (d / "figures" / (k + ".svg")).exists()
        and (d / "figures" / (k + ".png")).exists()
        and (d / "tables" / ("report_" + k + ".csv")).exists()
    )
print(len(pages), "nonempty pages, all chapter exports present")
