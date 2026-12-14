"""Paginated Overleaf tables with wrapping columns and repeated identifier fields."""

import pandas as pd


def escape(value):
    repl = {
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "≤": r"$\leq$",
        "≥": r"$\geq$",
        "→": r"$\rightarrow$",
        "·": r"$\cdot$",
        "°": r"$^\circ$",
        "Δ": r"$\Delta$",
        "×": r"$\times$",
        "¹²": r"$^{12}$",
    }
    text = "".join(repl.get(c, c) for c in str(value))
    for word, wrapped in [
        ("GeoTransformer", r"Geo\-Trans\-former"),
        ("Correspondence", r"Corre\-spon\-dence"),
        ("correspondence", r"corre\-spon\-dence"),
        ("normalized", r"nor\-mal\-ized"),
    ]:
        text = text.replace(word, wrapped)
    return text.replace("|", r"|\allowbreak{}")


def longtable(frame, title):
    cols = list(frame)
    ids = [
        k
        for k in (
            "scan",
            "trial",
            "local",
            "coarse",
            "offset",
            "method",
            "metric",
            "stage",
        )
        if k in cols
    ]
    if not ids:
        ids = cols[:1]
    value_cols = [c for c in cols if c not in ids]
    n = max(1, 5 - len(ids))
    lines = [
        r"% Include \usepackage{longtable,array} in the document preamble.",
        r"\begingroup\small\setlength{\tabcolsep}{2pt}",
    ]
    for start in range(0, len(value_cols), n):
        use = ids + value_cols[start : start + n]
        w = 0.87 / len(use)
        lines.extend(
            [
                r"\begin{longtable}{@{}"
                + (r">{\raggedright\arraybackslash\hspace{0pt}}p{" + f"{w:.4f}" + r"\linewidth}")
                * len(use)
                + r"@{}}",
                r"\caption{"
                + escape(title)
                + (f" (part {start // n + 1})" if len(value_cols) > n else "")
                + r"} \\",
                " & ".join(escape(c.replace("_", " ")) for c in use) + r" \\ \hline",
                r"\endhead",
            ]
        )
        for row in frame[use].itertuples(index=False, name=None):
            values = [
                "—" if pd.isna(x) else f"{x:.4g}" if isinstance(x, float) else str(x)
                for x in row
            ]
            lines.append(
                " & ".join(escape(x.replace("_", " ")) for x in values) + r" \\"
            )
        lines.append(r"\end{longtable}")
    return "\n".join(lines + [r"\endgroup"]) + "\n"
