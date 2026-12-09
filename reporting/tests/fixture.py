"""Create a tiny synthetic interface check. Never include its results in a study."""

import sys, json, numpy as np
from pathlib import Path

d = Path(sys.argv[1])
d.mkdir(parents=True)
rng = np.random.default_rng(37)
x = rng.uniform(-10, 10, (550, 3))
g = np.eye(4)
g[:3, 3] = [1.0, -2.0, 0.1]
np.savez(d / "pair.npz", source=x, target=x + g[:3, 3], G=g)
(d / "dataset.json").write_text(
    json.dumps(
        dict(
            name="Synthetic interface check",
            description="One artificial point pair. Exclude these results from scientific comparisons.",
            mode="pairs",
            arms=["fpfh"],
            pairs=[dict(scan="00001", file="pair.npz")],
        ),
        indent=2,
    )
)
