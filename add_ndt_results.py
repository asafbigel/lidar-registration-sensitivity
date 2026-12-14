"""Join archived four-method tables and the NDT sidecar without running registration."""

import argparse, shutil, json
from pathlib import Path
import numpy as np, pandas as pd
from ndt_extension import jobs, require, read_json, pose_errors


def ok(a, b):
    return pose_errors(np.linalg.solve(a, b))["success_1m_5deg"]


def main(e, old, run, out, public=None):
    t = out / "tables"
    require(not out.exists(), "Use fresh output")
    rd = lambda k: pd.read_csv(
        old / "tables" / (k + ".csv"), dtype={"scan": str}, float_precision="round_trip"
    )
    l, c, q = map(rd, ["local_trials", "local_checks", "reference_quality"])
    refs = q[q.method == "plane_icp"].set_index(["stage", "scan"])
    expected = list(jobs(e, run))
    require(
        expected == read_json(run / "plan.json")["jobs"] and len(expected) == 88,
        "Plan mismatch",
    )
    L = []
    C = []
    Q = []
    cache = {}
    timing = []
    for j in expected:
        i, s, b = j["scan"], j["stage"], j["base"]
        d = read_json(run / "local" / s / (i + ".json"))
        a = read_json(e / "local" / b / (i + ".json"))
        m = d["methods"]["ndt"]
        p = a["methods"]["plane_icp"]
        G = d["G"]
        require(d["job"] == j and G == a["G"], "Provenance mismatch")
        key = lambda v: [
            (r["id"], r["init"], r["translation"], r["yaw"], r["reused_zero"])
            for r in v["rows"]
        ]
        require(all(key(m) == key(v) for v in a["methods"].values()), "Unmatched grid")
        z = refs.loc[b, i]
        eligible = not m["flags"]
        valid = not p["flags"]
        common = eligible and all(not v["flags"] for v in a["methods"].values())
        meta = dict(stage=s, scan=i, method="ndt", eligible=eligible)
        geo = dict(georef_overlap=z.georef_overlap, block=z.block)
        ref = m["reference"]
        T = ref["transform"]
        Q.append(
            dict(
                **meta,
                **geo,
                flags="|".join(m["flags"]),
                **m["ref_shift"],
                prep_s=ref["preprocessing_s"],
                overlap=m["ref_fit"]["overlap_1m"],
            )
        )
        for r in m["rows"]:
            v = r["result"]
            X = v["transform"]
            k = (i, r["id"])
            if r["reused_zero"]:
                require(X == T and r["init"] == G, "Invalid zero")
                continue
            if s == "primary":
                cache[k] = (X, np.linalg.solve(G, T))
            err = r["error"]
            own = ok(T, X)
            plane = ok(p["reference"]["transform"], X)
            require(
                own == err["success_1m_5deg"]
                and np.allclose(
                    list(err.values()),
                    [pose_errors(np.linalg.solve(T, X))[f] for f in err],
                ),
                "Metric mismatch",
            )
            row = dict(**meta, trial=r["id"], common=common, converged=v["converged"])
            L.append(
                dict(
                    **row,
                    **geo,
                    translation=r["translation"],
                    yaw=r["yaw"],
                    success=own,
                    relaxed=err["success_2m_10deg"],
                    common_plane_success=plane,
                    plane_eligible=valid,
                    success_so3=err["translation_error_m"] < 1
                    and err["rotation_error_deg"] < 5,
                    solver_s=v["runtime_s"],
                    **err,
                    **r["fit"],
                )
            )
            C.append(
                dict(
                    **row,
                    own=own,
                    plane=plane,
                    G=ok(G, X),
                    valid=valid,
                    iteration=v["iterations"],
                    changed=cache[k][0] != X,
                    inliers=v["inliers"],
                )
            )
            timing.append(
                dict(
                    **row,
                    status=v["details"]["status"],
                    pcl_stop=v["details"]["pcl_stop"],
                    fixed=ok(cache[k][1], np.linalg.solve(G, X)),
                    G=ok(G, X),
                    own=own,
                )
            )
    require(len(L) == 5936, "Incomplete trials")
    t.mkdir(parents=True)
    save = lambda k, f: f.to_csv(t / (k + ".csv"), index=False)
    for k in [
        "global_checks",
        "before_after",
        "shuffle",
        "network_calls",
        "site_map",
        "component_times",
    ]:
        shutil.copy2(old / "tables" / (k + ".csv"), t)
    for k in ["geography.json", "failure_examples.json"]:
        shutil.copy2(old / k, out)
    if public:
        d = read_json(public)
        require(not d["flags"], "Public reference failed screening")
        save(
            "public_ndt",
            pd.DataFrame(
                [
                    dict(
                        scan=d["scan"],
                        trial=r["id"],
                        **r["error"],
                        **r["fit"],
                        solver_s=r["result"]["runtime_s"],
                    )
                    for r in d["rows"]
                    if not r["reused_zero"]
                ]
            ),
        )
    summary = []

    def summarize(group, x):
        for method, v in x.groupby("method"):
            summary.append(
                dict(
                    cohort=group,
                    method=method,
                    sites=v.scan.nunique(),
                    n=len(v),
                    own=v.own.sum(),
                    plane=v.plane.sum(),
                    G=v.G.sum(),
                    converged=v.converged.sum(),
                )
            )

    summarize("original_four", c[c.common & c.stage.eq("primary")])
    original = c[c.common & c.stage.eq("primary") & c.method.eq("icp")]
    excluded = []
    for r in Q:
        n = int(original.scan.eq(r["scan"]).sum())
        if r["stage"] == "primary" and n and not r["eligible"]:
            reason = r["flags"].replace("_", " ")
            excluded.append(
                f"Site {r['scan']} lost eligibility ({reason}, reference shift {r['translation_error_m']:.2f} m). This removes {n} starts per method."
            )
    allowed = {(r["stage"], r["scan"]) for r in Q if r["eligible"]}
    for name, f, rows in [
        ("local_trials", l, L),
        ("local_checks", c, C),
        ("reference_quality", q, Q),
    ]:
        g = pd.DataFrame(rows)
        require(set(g) == set(f), name + " schema mismatch " + str(set(g) ^ set(f)))
        if "common" in f:
            f["common_four"] = f.common
            f["common"] &= np.array(
                [(s, i) in allowed for s, i in zip(f.stage, f.scan)]
            )
        x = pd.concat([f, g], ignore_index=True)
        require(
            not x.duplicated(
                ["stage", "scan", "method"] + (["trial"] if "trial" in x else [])
            ).any(),
            "Duplicate keys",
        )
        save(name, x)
        if name == "local_checks":
            v = x[x.stage == "primary"]
            summarize("paired_five", v[v.common])
            summarize("all_starts_G_only", v)
    save("cohorts", pd.DataFrame(summary))
    print(pd.DataFrame(summary).to_string(index=False))
    u = pd.DataFrame(timing)
    save("ndt_checks", u)
    h = u[u.eligible]
    primary = h[h.stage == "primary"]
    sens = []
    for s, v in h[h.stage != "primary"].groupby("stage"):
        w = primary.merge(v, on=["scan", "trial"], validate="one_to_one")
        sens.append(
            dict(
                stage=s,
                method="ndt",
                sites=w.scan.nunique(),
                n=len(w),
                primary=w.own_x.sum(),
                variant=w.own_y.sum(),
                gains=(~w.own_x & w.own_y).sum(),
                losses=(w.own_x & ~w.own_y).sum(),
                fixed_primary_T0=w.fixed_y.sum(),
                G_primary=w.G_x.sum(),
                G_variant=w.G_y.sum(),
            )
        )
    save("ndt_sensitivity", pd.DataFrame(sens))
    orig = rd("matched_sensitivity")
    save("matched_sensitivity", pd.concat([orig, pd.DataFrame(sens)[orig.columns]]))
    cfg = read_json(old / "dataset.json")
    cfg["expected"].update(primary_trials=10780, total_trials=25360)
    cfg.update(
        name="Munich · Five local methods",
        cohort_note=" ".join(excluded),
        provenance="November 25 archive and December 10 PCL NDT extension",
        protocol="Same 0.5 m sampling, 20,000 point cap and 50 iterations. The original methods use a nominal 3 m gate. NDT uses 3 m cells, step 10 and epsilon 1e−6. Zero defines each reference and is excluded.",
        settings_note="NDT has no ICP gate. Resolution, step and epsilon apply only to NDT. Missing contrasts have no bar. See the counts for exact zeros.",
    )
    (out / "dataset.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["extension", "four", "runs", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--public", type=Path)
    main(*vars(p.parse_args()).values())
