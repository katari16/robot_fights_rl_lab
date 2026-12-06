"""Build a local HTML experiment diary from measured results and short notes."""

import argparse
import html
import json
from pathlib import Path


def build(manifest, output):
    data = json.loads(manifest.read_text())
    from fighter.plot import plot

    plot(manifest, output.parent / "development.svg")
    escape = html.escape
    cards = []
    for entry in data["entries"]:
        rows = []
        if entry.get("evaluation"):
            evaluation = json.loads((manifest.parent / entry["evaluation"]).read_text())
            results = evaluation["summary"][entry["policy"]]
            for rival, result in results.items():
                name = Path(rival).stem if "/" in rival else rival
                rows.append(
                    f"<tr><td>{escape(name)}</td><td>{result['wins']}</td><td>{result['draws']}</td><td>{result['losses']}</td><td>{result['mean_points_for']:.2f} : {result['mean_points_against']:.2f}</td><td>{result['own_falls']}</td></tr>"
                )
        table = (
            "<table><thead><tr><th>Opponent</th><th>Wins</th><th>Draws</th><th>Losses</th><th>Mean points</th><th>Falls</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
            if rows
            else ""
        )
        video = ""
        if entry.get("video"):
            video = f'<video controls preload="metadata" poster="{escape(entry["poster"], quote=True)}"><source src="{escape(entry["video"], quote=True)}" type="video/mp4"></video><p class="caption">{escape(entry.get("caption", "Recorded physical rollout."))}</p>'
        cards.append(
            f'<section><p class="meta">{escape(entry["stage"])}</p><h2>{escape(entry["title"])}</h2><p>{escape(entry["note"])}</p>{video}{table}</section>'
        )
    source = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>G1 fighter experiment diary</title>
<style>body{{margin:0;background:#f4f6f7;color:#172c3c;font:17px/1.6 system-ui,sans-serif}}main{{max-width:1000px;margin:0 auto;padding:40px 24px}}h1{{font-size:32px;margin:0}}h2{{font-size:24px;margin:0 0 12px}}p{{max-width:80ch}}header{{margin-bottom:32px}}.meta,.caption{{font-size:14px;color:#526777}}section{{padding:28px;background:white;border:1px solid #d5dfe5;border-radius:8px;margin:22px 0}}video,img{{display:block;width:100%;height:auto;border-radius:5px}}table{{border-collapse:collapse;width:100%;font-size:14px;margin-top:20px}}th,td{{padding:9px 10px;text-align:left;border-bottom:1px solid #e1e7eb}}a{{color:#166180}}.scroll{{overflow:auto}}footer{{font-size:14px;color:#526777;margin:32px 0}}@media(max-width:600px){{main{{padding:24px 12px}}section{{padding:18px}}table{{font-size:12px}}th,td{{padding:6px}}}}</style></head>
<body><main><header><p class="meta">Robot fights RL lab · Unitree G1</p><h1>Fighter experiment diary</h1><p>{escape(data["introduction"])}</p></header>
<section><h2>Architecture</h2><img src="../../assets/fighter-architecture.svg" alt="Kimodo motion generation, physical qualification, skill selection and two frozen GigaBrain controllers in shared MuJoCo physics"><p class="caption">The selector learns tactics. GigaBrain handles joint-level execution. mjswan displays the measured states.</p></section>
<section><h2>Development results</h2><img src="development.svg" alt="Wins, draws and losses against the cyclic opponent, separated by robot model"><p class="caption">Six matches per checkpoint against the cyclic opponent. Gloved and ungloved experiments are separate. Fixed-rate ticks and skill decisions are different sample units.</p></section>{"".join(cards)}<footer>{escape(data["evaluation_note"])}<p><a href="../../fighter.md">Setup and commands</a> · <a href="../../fighter_research.md">Research references</a> · <a href="experiments.json">Experiment manifest</a></p></footer></main></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.manifest, args.output)
