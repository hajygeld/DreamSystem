"""Draw figures/results.svg from reproduced.json (run `python reproduce.py` first). Standard library only.

One row per result: the observed score as a dot, the reassignment controls as a grey band (the envelope of mean +- 2 SD
of the two control types; not a confidence interval, and without the selection corrections reported in the technical
note). The same numbers are in the README table."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = [
    ("pair_matching/earlier_reports_only", "Which night a dream came from", "63 pairs of nights"),
    ("pair_profile_seen/all_other_reports", "How two dreams differed: what was seen", "136 pairs of nights"),
    ("pair_profile_ten/all_other_reports", "How two dreams differed: all ten ratings", "138 pairs of nights"),
    ("single_night/earlier_reports_only", "One night on its own", "61 nights"),
]
LO, HI = 0.35, 0.85            # axis range, share of pairs or nights
W, LEFT, RIGHT, TOP, ROWH = 860, 330, 70, 74, 62


def main():
    res = json.loads((HERE / "reproduced.json").read_text())
    ends = res["endpoints"]
    if not all("shuffle" in ends[k] for k, _, _ in ROWS):
        raise SystemExit("reproduced.json has no controls; run `python reproduce.py` (without --controls 0) first")
    plot_w = W - LEFT - RIGHT

    def x(v):
        return LEFT + (v - LO) / (HI - LO) * plot_w
    height = TOP + ROWH * len(ROWS) + 64
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" aria-labelledby="t d" font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
         '<title id="t">Dream System: observed scores against reassignment controls</title>',
         '<desc id="d">Four results from 13 people wearing a home EEG headband: observed scores and reassignment-control bands (mean plus or minus two standard deviations of each control type). '
         'The ten-dimension content score overlaps its control band; the bands include no correction for selection.</desc>',
         '<style>.bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.grid{stroke:#e4e3df}.ref{stroke:#8a8983}.band{fill:#d9d8d2}.tick{stroke:#8a8983}.dot{fill:#2a78d6;stroke:#fcfcfb}'
         '@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}.t2{fill:#c3c2b7}.grid{stroke:#34342f}.ref{stroke:#8f8e86}.band{fill:#44443e}.tick{stroke:#8f8e86}.dot{fill:#3987e5;stroke:#1a1a19}}</style>',
         f'<rect class="bg" width="{W}" height="{height}"/>',
         '<text class="t1" x="24" y="32" font-size="17" font-weight="600">How often the system is right</text>',
         '<text class="t2" x="24" y="53" font-size="13">Blue: the system. Grey: what it scores when each person\'s EEG is mixed up among their own nights (mean ± 2 SD).</text>']
    bottom = TOP + ROWH * len(ROWS)
    for v in (0.4, 0.5, 0.6, 0.7, 0.8):
        cls = "ref" if v == 0.5 else "grid"
        dash = ' stroke-dasharray="3 3"' if v == 0.5 else ""
        o.append(f'<line class="{cls}" x1="{x(v):.1f}" y1="{TOP - 6}" x2="{x(v):.1f}" y2="{bottom}" stroke-width="1"{dash}/>')
        o.append(f'<text class="t2" x="{x(v):.1f}" y="{bottom + 20}" font-size="12" text-anchor="middle">{int(v * 100)}%</text>')
    for r, (key, label, sub) in enumerate(ROWS):
        e = ends[key]
        y = TOP + ROWH * r + ROWH / 2
        lo = min(e[k]["mean"] - 2 * e[k]["sd"] for k in ("shuffle", "shift"))
        hi = max(e[k]["mean"] + 2 * e[k]["sd"] for k in ("shuffle", "shift"))
        o.append(f'<text class="t1" x="24" y="{y - 3:.1f}" font-size="14">{label}</text>')
        o.append(f'<text class="t2" x="24" y="{y + 15:.1f}" font-size="12">{sub}</text>')
        o.append(f'<rect class="band" x="{x(lo):.1f}" y="{y - 7:.1f}" width="{x(hi) - x(lo):.1f}" height="14" rx="4"><title>controls: {lo:.0%} to {hi:.0%}</title></rect>')
        for k in ("shuffle", "shift"):
            o.append(f'<line class="tick" x1="{x(e[k]["mean"]):.1f}" y1="{y - 7:.1f}" x2="{x(e[k]["mean"]):.1f}" y2="{y + 7:.1f}" stroke-width="2"><title>{k} control mean {e[k]["mean"]:.1%}</title></line>')
        o.append(f'<circle class="dot" cx="{x(e["score"]):.1f}" cy="{y:.1f}" r="7" stroke-width="2"><title>observed {e["score"]:.1%} ({e["correct"]:g} of {e["n"]})</title></circle>')
        o.append(f'<text class="t1" x="{x(e["score"]) + 13:.1f}" y="{y + 5:.1f}" font-size="14" font-weight="600">{e["score"]:.0%}</text>')
    o.append("</svg>")
    out = HERE / "figures" / "results.svg"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(o), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
