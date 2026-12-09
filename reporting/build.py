"""Build a fresh report. No estimator is invoked in tables mode."""

import argparse, hashlib, json, os, shutil, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", nargs="?", default=str(ROOT / "datasets/munich"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--run-pairs",
        action="store_true",
        help="Explicitly run registration on prepared new pairs",
    )
    p.add_argument("--html-only", action="store_true")
    args = p.parse_args()
    d = Path(args.dataset).resolve()
    if d.is_file():
        d = d.parent
    if not (d / "dataset.json").is_file():
        p.error("Provide a dataset directory containing dataset.json. See README.md.")
    cfg = json.loads((d / "dataset.json").read_text())
    dest = (args.out or Path("reports") / d.name).resolve()
    if not args.out and dest.exists():
        import datetime

        dest = dest.with_name(
            dest.name + "-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        )
    if dest.exists():
        p.error("Output exists. Choose a fresh --out directory.")
    if dest.is_relative_to(d):
        p.error("Keep output outside the dataset.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=".building-", dir=dest.parent))
    print("Working directory", out, flush=True)
    os.environ.update(
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        if cfg["mode"] == "tables":
            if args.run_pairs:
                p.error("Existing results never require --run-pairs")
            (out / "tables").mkdir()
            for f in (d / "tables").glob("*.csv"):
                if not f.name.startswith("report_"):
                    shutil.copy2(f, out / "tables" / f.name)
            for k in ["failure_examples.json", "geography.json"]:
                if (d / k).exists():
                    shutil.copy2(d / k, out / k)
        elif cfg["mode"] == "pairs":
            if not args.run_pairs:
                p.error("Prepared pairs require --run-pairs. No registration started.")
            from pairs import run

            run(d, cfg, out)
        else:
            p.error("Unknown dataset mode")
        from story import render

        render(cfg, out)
        (out / "dataset.json").write_text(
            json.dumps(
                {
                    **{k: v for k, v in cfg.items() if k != "pairs"},
                    "mode": "tables",
                    "source_mode": cfg["mode"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if not args.html_only:
            subprocess.run(["node", str(ROOT / "print.cjs"), str(out)], check=True)
        (out / "SHA256SUMS").write_text(
            "".join(
                sha(f) + "  " + str(f.relative_to(out)) + "\n"
                for f in sorted(out.rglob("*"))
                if f.is_file()
            )
        )
    out.rename(dest)
    print(dest / "index.html")
    if not args.html_only:
        print(dest / "report.pdf")


if __name__ == "__main__":
    build()
