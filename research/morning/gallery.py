"""Turn the 37 predeclared home comparisons into a local, script-free case viewer."""

from __future__ import annotations

from html import escape

from dreamsystem.data import DIMENSION_NAMES

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6f8;color:#17293e;font:16px/1.5 system-ui,sans-serif}
main{max-width:880px;margin:auto;padding:38px 22px 60px}
header{border-top:4px solid #1255a7;padding:14px 0 6px}
header,small{color:#49607a;font-size:13px;letter-spacing:.03em}
h1{font-size:clamp(28px,5vw,40px);line-height:1.08;letter-spacing:-.04em;margin:16px 0}
h2{font-size:20px;margin:28px 0 12px}
p{margin:8px 0 16px}
a{color:#1255a7}
nav{display:flex;gap:8px;flex-wrap:wrap}
nav a{background:#fff;border:1px solid #cbd8e3;border-radius:6px;text-decoration:none;padding:7px 12px}
details{margin:8px 0;border:1px solid #d3dfe8;border-radius:8px;background:white}
summary{cursor:pointer;font-weight:600;padding:14px}
summary span{display:inline-block;font-weight:500;font-size:14px;color:#526881;margin-left:8px}
summary strong{float:right;font-size:14px}
details[open] summary{border-bottom:1px solid #e3e9f0}
.yes{color:#086450}.no{color:#a23e1b}
section{padding:6px 16px 17px}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}
th,td{padding:7px;border-bottom:1px solid #e8edf2}
th{font-weight:600}
thead{background:#f3f6f8}
footer{border-top:1px solid #d3dfe8;padding:15px 0;font-size:13px;margin-top:30px}
@media(max-width:620px){main{padding:18px 10px}summary span{display:block;margin:4px 0 0 15px}
th,td{padding:5px 2px;font-size:12px}section{padding:6px 8px 14px}summary strong{font-size:13px}}
"""
HEADER = """<!doctype html><html lang="en-US"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dream System | All 37 pairs</title><style>"""
INTRO = """</style></head><body><main id="top">
<header>Dream System 0.1.1</header>
<h1>Which dream went with which night?</h1>
<p>Dream System matched <b>28 of 37 pairs</b> after reading each night separately.
Explore every match and miss below. The same seven sleepers participated in the original
analysis, which matched 31 of these pairs. Some nights appear more than once.</p>
<p>Each reading used one night of EEG and the same earlier recordings and diary entries. The system predicted
two broad scene coordinates. The scoring step then compared both possible assignments of the
withheld reports. A match means the correct assignment scored higher.</p>
<p>Expand a pair to see which changes the model predicted. The ten rows translate that
same prediction into everyday terms. A pair can match even if individual details are wrong.
Equal ratings give no direction to check. Ratings were assigned by a blinded AI annotator.</p>
<h2>Jump to a sleeper</h2><p>Numbers follow the full 13-person study.</p><nav>"""
FOOTER = """<footer>Hajymyrat (Ata) Geldimuradov · Dream System 0.1.1.
Derived comparisons and annotations from <a href="https://doi.org/10.6084/m9.figshare.22147085.v1">LODE</a>,
V. Elce, D. Bergamo, G. Avvenuti, M. Bellesi and G. Bernardi,
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
The source authors did not conduct or endorse this work.
The content map also uses report features from
<a href="https://doi.org/10.6084/m9.figshare.22226692">Zhang and Wamsley</a>,
<a href="https://doi.org/10.6084/m9.figshare.22210684">Oudiette and colleagues</a> and
<a href="https://doi.org/10.60493/31mg4-mfq53">Kumral and colleagues</a> under the same license.
</footer></main></body></html>"""


def describe(delta, actual):
    if abs(delta) < 1e-12:
        return "No change", "No direction", ""
    arrow = "More" if delta > 0 else "Less"
    if actual == 0:
        return arrow, "Equal ratings", ""
    if delta * actual > 0:
        return arrow, "Agrees", "yes"
    return arrow, "Disagrees", "no"


def render(ds, eligible, values):
    """Render in original index order. Recompute assignment before displaying it."""
    people = sorted({p for p, _, _ in eligible})
    labels = [escape(DIMENSION_NAMES[name].capitalize()) for name in ds.rating_dims]
    sections = []
    correct = 0
    for p in people:
        number = p + 1
        rows = [(pair, h) for who, pair, h in eligible if who == p]
        cards = []
        wins = 0
        for (a, b), history in rows:
            n = len(history)
            delta = values[a, n] - values[b, n]
            margin = delta @ (ds.coords[a] - ds.coords[b])
            if abs(margin) < 1e-12:
                raise ValueError("Expected tie-free pair assignments")
            matched = margin > 0
            wins += int(matched)
            verdict, style = ("Matched", "yes") if matched else ("Missed", "no")
            first, second = map(int, ds.order[[a, b]])
            stage = escape(str(ds.stage[a]))
            lines = [
                (
                    f'<details><summary><strong class="{style}">{verdict}</strong>Nights {first} and {second}'
                    f"<span>{stage} · {n} earlier entries</span></summary><section>"
                ),
                f"<p>Compared with night {second}, what changed on night {first}?</p>",
                (
                    "<table><thead><tr><th>Detail</th><th>Prediction</th>"
                    f"<th>Night {first}</th><th>Night {second}</th><th>Direction</th></tr></thead><tbody>"
                ),
            ]
            for label, diff, left, right in zip(
                labels, delta @ ds.text_map[p], ds.ratings[a], ds.ratings[b], strict=True
            ):
                said, status, color = describe(diff, int(left) - int(right))
                lines.append(
                    f'<tr><th scope="row">{label}</th><td>{said}</td><td>{int(left)}</td>'
                    f'<td>{int(right)}</td><td class="{color}">{status}</td></tr>'
                )
            lines.append(
                "</tbody></table><small>Report ratings range from 0 (absent) to 3 (dominant). "
                "More and less describe a predicted difference. They cannot establish which objects were present.</small></section></details>"
            )
            cards.append("".join(lines))
        correct += wins
        sections.append(
            f'<h2 id="s{number}">Sleeper {number} · {wins} of {len(cards)} matched</h2>'
            + "".join(cards)
            + '<small><a href="#top">Back to top</a></small>'
        )
    if (len(eligible), correct, len(people)) != (37, 28, 7):
        raise ValueError("Unexpected case counts")
    nav = "".join(f'<a href="#s{p + 1}">Sleeper {p + 1}</a>' for p in people)
    return HEADER + STYLE + INTRO + nav + "</nav>" + "".join(sections) + FOOTER
