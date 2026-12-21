"""An offline interval plot with the underlying CSV tables alongside it."""

from html import escape
from itertools import groupby


def interval(row):
    if not row["episodes"]:
        return "—"
    rate, low, high = (row[k] for k in ("success_rate", "ci95_low", "ci95_high"))
    return (
        f'<svg viewBox="-6 0 212 24" role="img" aria-label="{rate:.1%}, 95% CI {low:.1%}–{high:.1%}">'
        f"<title>{rate:.1%} ({low:.1%}–{high:.1%})</title>"
        '<path d="M0 12H200 M0 8v8 M100 8v8 M200 8v8" stroke="#c0cdd3"/>'
        f'<path d="M{200 * low} 12H{200 * high}" stroke="#238178" stroke-width="3"/>'
        f'<circle cx="{200 * rate}" cy="12" r="5" fill="#073f40"/></svg>'
    )


def number(value):
    return "—" if value is None else f"{value:.2f}"


def write_plot(path, summary, status):
    first = summary[0]
    parts = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DOM-CR · DynamicVLA</title>
<style>
body {{max-width:1120px;margin:3rem auto;padding:0 1.5rem;font:15px/1.5 system-ui;color:#183146}}
h1 {{font-size:30px;margin:0}} h2 {{font-size:18px;margin:2rem 0 .6rem}}
p {{color:#435f71;margin:.5rem 0}} a {{color:#0c6c63;margin-right:1.4rem}}
section {{overflow:auto}} table {{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th {{white-space:nowrap;text-align:right;padding:.65rem;border-bottom:1px solid #dfe7ea}}
th {{background:#eef4f6;font-weight:600;font-size:13px}} td:first-child {{text-align:left}}
td:nth-child(5),th:nth-child(5) {{text-align:center}} svg {{width:212px;vertical-align:middle}}
</style><body>
<h1>DynamicVLA · DOM-CR</h1>
<p><strong>{status["completed_episodes"]} / {status["expected_episodes"]} trials · {status["status"]}</strong>
 · {first["mode"]} · {first["rendering_mode"]} · {first["delay_mode"]} delay</p>
<p>Each dot shows the success rate among completed trials. Lines show 95% Wilson intervals.
Missing values appear as dashes.</p>
<p><a href="summary.csv">Summary CSV</a><a href="per_scene.csv">Scenes CSV</a><a href="episodes.csv">Trials CSV</a></p>"""
    ]
    for hardware, rows in groupby(summary, key=lambda r: r["hardware"]):
        label = escape(hardware) if hardware else "All scenes"
        parts.append(f"""<h2>{label}</h2><section><table>
<thead><tr><th>Speed</th><th>Steps</th><th>Delay (ms)</th><th>Successes</th>
<th>0% &nbsp; &nbsp; · &nbsp; &nbsp; 50% &nbsp; &nbsp; · &nbsp; &nbsp; 100%</th>
<th>Rate</th><th>Chunks¹</th><th>Sim (s)¹</th><th>Wall (s)¹</th><th>Penalty (s)²</th></tr></thead><tbody>""")
        for r in sorted(
            rows, key=lambda r: (r["object_speed_scale"], r["sampling_steps"])
        ):
            rate = "—" if r["success_rate"] is None else f"{r['success_rate']:.1%}"
            delay = "—" if r["delay_mode"] == "measured" else f"{r['latency_ms']:g}"
            parts.append(f"""<tr><td>{r["object_speed_scale"]:g}×</td><td>{r["sampling_steps"]}</td>
<td>{delay}</td><td>{r["successes"]} / {r["episodes"]}</td><td>{interval(r)}</td><td>{rate}</td>
<td>{number(r["mean_chunks_success"])}</td><td>{number(r["mean_sim_s_success"])}</td>
<td>{number(r["mean_wall_s_success"])}</td><td>{number(r["mean_penalized_sim_s"])}</td></tr>""")
        parts.append("</tbody></table></section>")
    parts.append("""<p>¹ Mean generated chunks and control durations for successful trials only.</p>
<p>² Mean simulated task duration across completed trials, charging failures the full scene budget.</p>
</body></html>""")
    path.write_text("\n".join(parts), encoding="utf-8")
