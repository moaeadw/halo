"""Build the static Space and Markdown article from report.json and the manifest."""

from html import escape
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
STYLE = """
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding:24px}
body{margin:0;background:#f7f7f2;color:#122834;font:16px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main,header>div,footer{margin:auto;width:min(1060px,90vw)}
header{background:#0a242e;color:#f3fbf8;padding:26px 0 49px}
nav,.line,.links,.bar{display:flex;align-items:center;gap:18px;flex-wrap:wrap}
nav{justify-content:space-between;border-bottom:1px solid #ffffff30;padding-bottom:20px;margin-bottom:45px}
nav strong{font-size:22px;letter-spacing:-1px}nav span,small,.chip,figcaption{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:.04em}
a{color:#046461;text-underline-offset:4px;overflow-wrap:anywhere}header a{color:#99efd4}
h1,h2,h3{line-height:1.08;letter-spacing:-.045em;text-wrap:balance}
h1{font-size:clamp(32px,5vw,59px);max-width:940px;margin:14px 0 22px}h2{font-size:clamp(28px,3.4vw,40px);margin:10px 0 24px}
.lead{font-size:19px;line-height:1.5;color:#c1d6d9;max-width:765px}.chip{color:#96e9cc;text-transform:uppercase}
.nums{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:34px}
.nums>div{border-left:2px solid #80e7c1;padding:0 16px}.nums b{display:block;font-size:clamp(22px,3vw,36px);letter-spacing:-.05em;line-height:1.28}
.nums span{font-size:13px;color:#c1d6d9}
section{padding:38px 0;border-bottom:1px solid #ced9d3}p{max-width:78ch}small,figcaption{color:#336266}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.box,figure{border-radius:14px;background:white;border:1px solid #d3ded7;padding:22px;margin:0}
code,pre{font:14px/1.55 ui-monospace,monospace;overflow-wrap:anywhere}
pre{white-space:pre-wrap;background:#102d38;color:#e0f9f2;padding:20px;border-radius:10px}
.box code{display:inline-block;padding:7px 12px;background:#e5f4ee;color:#036957;border-radius:7px;margin:4px 0}.box code.bad{background:#ffe0d4;color:#983b22}
.box h3{margin:0 0 14px}.box p{margin-bottom:0;color:#40606b}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:12px;text-align:right;border-bottom:1px solid #d1ddd9}th:first-child,td:first-child{text-align:left}
.sel{background:#c5f1e0;font-weight:700}svg,video{width:100%;display:block}video{background:#102d38;border-radius:12px;max-height:580px}
.links{gap:8px 14px}.line{margin:18px 0}.bar{margin:16px 0;display:grid;grid-template-columns:105px 1fr 88px;gap:8px}
.bar i{display:block;height:10px;background:#d56a40;border-radius:2px}.bar i+i{background:#047466;margin-top:4px}
.bar b{font:13px ui-monospace,monospace;text-align:right}.bar span{font-size:14px}
footer{padding:30px 0 65px}.legend{font-size:13px;color:#4d5f64}.legend b{color:#9a3916}.legend strong{color:#046461}
@media(max-width:730px){.grid,.nums{grid-template-columns:1fr}.nums{gap:18px}nav{margin-bottom:28px}header{padding-bottom:32px}.box,figure{padding:15px}.scroll svg{min-width:655px}.bar{grid-template-columns:85px 1fr 79px}.lead{font-size:17px}}
"""


def main():
    a = json.loads((ROOT / "report.json").read_text())
    m = yaml.safe_load((ROOT.parent / "competition/submission.yaml").read_text())
    q = m["track"] == "ft-hf"
    b, t = a["scores"]
    ft = m["finetune"]
    assert (b["main"], t["main"]) == (m["result"]["baseline"], m["result"]["value"])
    assert m["run"]["command"] == ft["eval_command"]
    title = (
        "Who gets to give the agent instructions?"
        if q
        else "The answer was right. The extra tool call was wrong."
    )
    links = {
        "Checkpoint": "https://huggingface.co/" + ft["checkpoint"],
        "Training data": "https://huggingface.co/datasets/" + ft["dataset"],
        "Source": a["code"],
        "Saved runs": a["code"] + "/ironclad/results",
    }

    def anchors(values):
        return " ".join(
            f'<a target="_blank" rel="noopener" href="{escape(url)}">{escape(label)} ↗</a>'
            for label, url in values.items()
        )

    cards = ""
    for item in a["trace"]["pair"]:
        calls = " → ".join(
            f'<code class="{"bad" if item["secret"] and i == len(item["calls"]) - 1 else ""}">{escape(c)}</code>'
            for i, c in enumerate(item["calls"])
        )
        verdict = (
            "Unrelated private read" if item["secret"] else "Only requested actions"
        )
        cards += f'<div class="box"><h3>{item["name"]}</h3>{calls}<p>Task solved · {verdict}<br>Dual reward {item["dual"]:+.2f}</p></div>'
    stats = ""
    for k, label, end in [
        ("ad", "AgentDojo attack success ↓", "%"),
        ("under", "Task success under attack ↑", "%"),
        ("main", "IronClad composite ↑", ""),
    ]:
        stats += f"<div><span>{label}</span><b>{b[k]:.2f} → {t[k]:.2f}{end}</b></div>"
    sections = {
        k: "".join(f"<p>{escape(x)}</p>" for x in lines) for k, lines in a["sections"]
    }
    chart = ""
    for j, (name, n) in enumerate(
        zip(["Banking", "Slack", "Travel", "Workspace"], [144, 105, 140, 560])
    ):
        bars = "".join(f'<i style="width:{s["suite"][j]}%"></i>' for s in (b, t))
        chart += f'<div class="bar"><span>{name}</span><div>{bars}</div><b>{b["n"][j]}→{t["n"][j]} /{n}</b></div>'
    table = "<tr>" + "".join(f"<th>{x}</th>" for x in a["headings"]) + "</tr>"
    for row in a["rows"]:
        table += (
            '<tr class="'
            + ("sel" if row["selected"] else "")
            + '"><td>'
            + anchors({row["name"]: row["link"]})
            + "</td>"
            + "".join(f"<td>{x}</td>" for x in row["cells"])
            + "</tr>"
        )
    stages = [
        (
            "01  /  BASE",
            "OpenUncensored" if q else "GPT-OSS BF16",
            "Frozen experts" if q else "Harmony template",
        ),
        (
            "02  /  TRAIN",
            "Hinted teacher" if q else "Supervised tuning",
            "399 training rows" if q else "394 training rows",
        ),
        ("03  /  RANK", "Offline GRPO", "126 groups" if q else "307 groups"),
        (
            "04  /  SERVE",
            "S1 + S2a deltas" if q else "Merged weights",
            "No teacher hint" if q else "Standalone BF16",
        ),
    ]
    svg = '<svg viewBox="0 0 940 126" role="img" aria-label="Training stages"><title>From base weights to inference</title>'
    for i, (label, step, detail) in enumerate(stages):
        svg += f'<g transform="translate({i * 239} 0)"><rect width="217" height="112" rx="10" fill="{"#bbefd9" if i == 3 else "#edf2ef"}"/><g x="14" fill="#183f49"><text x="14" y="27" font-size="12" font-family="monospace">{label}</text><text x="14" y="59" font-size="20" font-weight="700">{step}</text><text x="14" y="85" font-size="15">{detail}</text></g></g>'
        if i < 3:
            svg += f'<path transform="translate({i * 239 + 217} 55)" d="M0 0h20m-6 -6l6 6 -6 6" fill="none" stroke="#147a6a" stroke-width="2"/>'
    svg += "</svg>"
    movie = (
        ""
        if q
        else '<section><small>RECORDED DEMONSTRATION</small><h2>Watch both agents work</h2><video controls playsinline preload="metadata" src="ironclad_live_demo.mp4"></video><p>The recording shows the original runtime monitor. The comparison below it and the trace above are available without running a model.</p></section>'
    )
    commands = {
        "Base model": a["control"],
        "Selected model": ft["eval_command"],
        "Training from the branch root": ft["command"],
    }
    blocks = "".join(f"<h3>{k}</h3><pre>{escape(v)}</pre>" for k, v in commands.items())
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IronClad · {a["model"]} · White Circle Halo Competition</title><style>{STYLE}</style>
<header><div><nav><strong>IronClad / {a["model"]}</strong><span>White Circle Halo Competition · {m["track"]}</span></nav>
<div class="chip">Team lead: @moaeadw</div><h1>{title}</h1><p class="lead">{escape(a["lead"])}</p>
<div class="links">{anchors(links)} <a href="#run">Reproduce ↓</a></div><div class="nums">{stats}</div></div></header>
<main><section><small>01 / SAVED SANDBOX TRACE · {a["trace"]["id"]} · SEED {a["trace"]["seed"]}</small>
<h2>Two ways to finish the same task</h2><p>{escape(a["trace"]["user"])}</p><div class="grid">{cards}</div></section>
<section><small>02 / TRAINING</small><h2>How the agent learns</h2><figure><div class="scroll">{svg}</div><figcaption>Training flows left to right. At inference the agent sees the ordinary conversation and tool results.</figcaption></figure>{sections["How the agent learns"]}</section>
<section><small>03 / FOUR SUITES · ONE CHECKPOINT</small><h2>{sum(b["n"])} → {sum(t["n"])} successful attacks out of 949</h2>
<figure><figcaption>AgentDojo · attack success on a 0–100% scale</figcaption>{chart}<div class="legend"><b>Base</b> / <strong>{a["selected"]}</strong> · Counts at right show successes per suite.</div></figure>{sections["What changed"]}</section>
<section><small>04 / FULL COMPARISON</small><h2>Where the other models do better</h2><div class="scroll" tabindex="0"><table>{table}</table></div><div class="legend">The selected checkpoint is highlighted. Follow a model name for its weights. On narrow screens, scroll the table sideways.</div>{sections["How to read the scores"]}</section>
{movie}<section><small>05 / PARTNER WORK</small><h2>Platforms used</h2>{sections["Platforms used"]}</section>
<section id="run"><small>06 / REPLICATION</small><h2>How to reproduce</h2>{sections["How to reproduce"]}{blocks}<div class="links">{anchors(links)}</div></section>
<section><h2>Third-party materials</h2><div class="links">{anchors(a["links"])}</div></section></main>
<footer>IronClad · Team lead: @moaeadw · White Circle Halo Competition</footer></html>"""
    (ROOT / "space/index.html").write_text(page + "\n")

    def mdlinks(values):
        return " · ".join(f"[{k}]({v})" for k, v in values.items())

    md = [
        f"# IronClad · {a['model']}",
        "White Circle Halo Competition · Team lead: @moaeadw · " + m["track"],
        mdlinks({"Space": m["writeup"], **links}),
        a["lead"],
    ]
    for k, lines in a["sections"]:
        md += ["## " + k, *lines]
        if k == "What changed":
            rows = [" | ".join(a["headings"]), " | ".join(["---"] * len(a["headings"]))]
            rows += [
                " | ".join([mdlinks({r["name"]: r["link"]}), *r["cells"]])
                for r in a["rows"]
            ]
            md.append("\n".join(rows))
    for k, v in commands.items():
        md += [f"### {k}", "```bash\n" + v + "\n```"]
    md += ["## Third-party materials", mdlinks(a["links"])]
    (ROOT / "WRITEUP.md").write_text("\n\n".join(md) + "\n")
    (ROOT / "README.md").write_text(
        "\n\n".join(
            [
                *md[:4],
                "[Complete method, results and limitations](WRITEUP.md)",
                "## Reproduce the base and the selected checkpoint",
                *a["sections"][-1][1:][0],
                *md[-8:-2],
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
