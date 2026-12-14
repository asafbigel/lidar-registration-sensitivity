import html, json, base64
from build import ROOT

e = lambda x: html.escape(str(x))


def publish(cfg, out, chapters, counts, sites, n):
    def image(k):
        return (
            "data:image/svg+xml;base64,"
            + base64.b64encode((out / "figures" / (k + ".svg")).read_bytes()).decode()
        )

    from story import label

    nav = []
    sections = []
    text = []
    for i, c in enumerate(chapters, 1):
        k = c["key"]
        title = e(c["title"])
        caption = e(c["caption"])
        section = e(c["section"])
        nav.append(f'<a href="#{k}">{i:02} &nbsp; {section}</a>')
        frame = c["frame"]
        table = frame.to_html(
            index=False, border=0, na_rep="—", float_format=lambda x: f"{x:.4g}"
        )
        csv = base64.b64encode(frame.to_csv(index=False).encode()).decode()
        controls = f'<a download="{k}.csv" href="data:text/csv;base64,{csv}">Download data ↓</a>'
        mini = ""
        if k in [
            "references",
            "decisions",
            "initializers",
            "exclusion",
            "cost",
            "local_cost",
        ]:
            display = frame.copy()
            if k == "exclusion":
                display = frame[["method", "sample", "n", "success", "georef"]].copy()
                display["sample"] = display["sample"].map(
                    {"All eligible": "Full", "After exclusion": "Reduced"}
                )
                if len(display) > 18:
                    display["Plane / n"] = (
                        display.success.astype(str) + "/" + display.n.astype(str)
                    )
                    display = display.pivot(
                        index="method", columns="sample", values="Plane / n"
                    ).reset_index()
                    display.columns = ["method", "Full plane / n", "Reduced plane / n"]
            if k == "cost":
                display = frame[["method", "n", "calls", "median_seconds"]]
            if k == "decisions":
                display = frame[["method", "n", "accepted", "plane", "georef"]]
            if k == "references":
                display = frame[["method", "own", "plane", "G", "relaxed", "joint"]]
            display = display.rename(
                columns={
                    "first_plane": "First",
                    "final_plane": "Final",
                    "final_G": "Final vs G",
                    "median_seconds": "Median (s)",
                    "joint": "Own + stop",
                    "success": "Plane",
                }
            )
            if "method" in display:
                display["method"] = display.method.map(label)
            mini = (
                '<div class="mini">'
                + display.to_html(
                    index=False, border=0, float_format=lambda x: f"{x:.2f}"
                )
                + "</div>"
            )
        sections.append(f"""<section class="step" id="{k}" aria-labelledby="h{k}">
        <div class="copy"><div class="eyebrow">{i:02} / {len(chapters):02} &nbsp; · &nbsp; {section}</div>
        <h2 id="h{k}">{title}</h2><p>{e(c["body"])}</p>{mini}
        <details><summary>View data · {len(frame)} rows</summary><div class="scroll" tabindex="0">{table}</div>{controls}</details></div>
        <figure><img alt="{section}. {caption}. Numeric values are in the accompanying table." src="{image(k)}"><figcaption>{caption}</figcaption></figure>
        <div class="folio">{e(cfg["name"])} &nbsp; / &nbsp; {i + 1:02}</div></section>""")
        text.extend(
            [
                c["section"],
                c["title"],
                c["body"],
                c["caption"],
                frame.to_string(index=False)
                if len(frame) <= 20
                else "See tables/report_" + k + ".csv",
            ]
        )
    # The cover is a scaled mosaic of actual cell rates, one panel per method.
    grid = next(c["frame"] for c in chapters if c["key"] == "grid")
    art = []
    for j, (m, g) in enumerate(grid.groupby("method", sort=False)):
        xs = sorted(g.translation.unique())
        ys = sorted(g.yaw.unique(), reverse=True)
        x0 = (j % 2) * 248 + 8
        y0 = (j // 2) * 220 + 18
        art.append(
            f'<text x="{x0}" y="{y0}" fill="#e5f4f1" font-size="15">{e(label(m))}</text>'
        )
        for r in g.itertuples():
            u = r.mean
            x = x0 + xs.index(r.translation) * 42
            y = y0 + 14 + ys.index(r.yaw) * 34
            color = (
                "rgb("
                + ",".join(
                    str(round(a + (b - a) * u))
                    for a, b in zip((36, 66, 82), (108, 243, 194))
                )
                + ")"
            )
            art.append(
                f'<rect x="{x}" y="{y}" width="39" height="31" rx="2" fill="{color}"><title>{r.translation:g} m, {r.yaw:g}° · {r.sum}/{r.size}</title></rect>'
            )
    facts = [
        (counts["sites"], "Scheduled sites"),
        (f"{counts['primary_trials']:,}", "Primary local trials"),
        (sites, "Shared sites"),
        (f"{n:,}", "Shared starts per method"),
    ]
    facts = "".join(
        f"<div><strong>{v}</strong><span>{k}</span></div>" for v, k in facts
    )
    scope = cfg.get(
        "limits",
        "No independent validation information was supplied. Report conditional recovery only.",
    )
    name = e(cfg["name"])
    protocol = e(
        cfg.get("protocol", "Prepared source and target pairs with controlled starts.")
    )
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Registration recovery | {name}</title><style>{(ROOT / "style.css").read_text()}</style></head><body>
    <a class="skip" href="#distance">Skip to results</a>
    <header><a href="#top" class="brand"><b>◩</b> &nbsp; LiDAR / Registration</a><span id="current">Overview</span>
    <button id="mode" hidden>Static view</button><button onclick="print()">Print</button>
    <details id="menu"><summary>Contents</summary><nav>{"".join(nav)}<a href="#scope">Interpretation</a></nav></details><i id="progress"></i></header>
    <main><section class="cover" id="top"><div class="hero"><div><div class="eyebrow">Registration study &nbsp; / &nbsp; {name}</div>
    <h1>When does<br>registration<br><em>recover?</em></h1><p>{e(cfg.get("description", "A controlled comparison of registration methods."))}</p>
    <a href="#distance" class="start">Explore the results &nbsp; ↓</a></div>
    <div class="art"><svg viewBox="0 0 482 {661 if grid.method.nunique() > 4 else 441}" role="img" aria-label="Recovery grids for the local methods. Detailed values follow in the combined perturbations chapter.">{"".join(art)}</svg>
    <small>Offset increases rightward. Yaw increases upward.<br><i class="scale"></i> &nbsp; Recovery from 0 to 100% · zero start omitted</small></div></div>
    <div class="facts">{facts}</div></section>
    <article><aside aria-hidden="true"></aside><div class="steps">{"".join(sections)}</div></article>
    <section class="end" id="scope"><div class="eyebrow">Interpretation &nbsp; / &nbsp; {name}</div><h2>What the results support</h2>
    <p class="findings">{e(cfg["findings"])}</p><div class="notes"><div><h3>Design</h3><p>{protocol}</p><h3>Evidence</h3><p>{e(cfg.get("provenance", "User-supplied prepared data"))}</p></div>
    <div><h3>Limits</h3><p>{e(scope)}</p><h3>Reading the rates</h3><p>Starts at one site share geometry. Compare methods on matched sites and report the denominator. A returned pose can miss the threshold. An excluded reference is a separate outcome.</p></div></div>
    <a href="#top">Back to overview ↑</a><div class="folio">{name} &nbsp; / &nbsp; {len(chapters) + 2:02}</div></section></main>
    <script>{(ROOT / "scroll.js").read_text()}</script></body></html>"""
    (out / "index.html").write_text(body)
    (out / "summary.txt").write_text(
        "\n\n".join(
            [
                cfg["name"],
                cfg.get("description", ""),
                str(counts),
                cfg["findings"],
                *text,
                cfg.get("protocol", ""),
                scope,
            ]
        )
    )
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                **counts,
                shared_sites=sites,
                starts_per_method=n,
                chapters=[c["key"] for c in chapters],
            ),
            indent=2,
        )
    )
