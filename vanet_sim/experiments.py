"""Parameter sweep experiments across node density, mobility, and routing protocols."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from vanet_sim.models import SimConfig, SimMetrics
from vanet_sim.simulator import VANETSimulator


def run_density_sweep(
    densities: Iterable[int] = (15, 30, 50, 75, 100),
    protocols: Iterable[str] = ("flooding", "greedy", "aodv"),
    scenario: str = "highway",
    max_speed: float = 28.0,
    duration: float = 20.0,
    seed: int = 42,
) -> list[SimMetrics]:
    """Evaluate routing protocols across varying vehicle densities."""
    results: list[SimMetrics] = []
    for proto in protocols:
        for count in densities:
            cfg = SimConfig(
                scenario=scenario,
                protocol=proto,
                num_vehicles=count,
                min_speed=max(5.0, max_speed * 0.45),
                max_speed=max_speed,
                duration=duration,
                seed=seed,
            )
            metrics = VANETSimulator(cfg).run()
            results.append(metrics)
    return results


def run_mobility_sweep(
    speeds: Iterable[float] = (10.0, 20.0, 30.0, 40.0),
    protocols: Iterable[str] = ("flooding", "greedy", "aodv"),
    scenario: str = "highway",
    num_vehicles: int = 45,
    duration: float = 20.0,
    seed: int = 42,
) -> list[SimMetrics]:
    """Evaluate routing protocols across varying maximum vehicle speeds."""
    results: list[SimMetrics] = []
    for proto in protocols:
        for spd in speeds:
            cfg = SimConfig(
                scenario=scenario,
                protocol=proto,
                num_vehicles=num_vehicles,
                min_speed=max(4.0, spd * 0.45),
                max_speed=spd,
                duration=duration,
                seed=seed,
            )
            metrics = VANETSimulator(cfg).run()
            results.append(metrics)
    return results


def export_results(
    density_results: list[SimMetrics],
    mobility_results: list[SimMetrics],
    output_dir: str | Path = "results",
) -> dict[str, Path]:
    """Save sweep results as CSV, JSON, and a standalone SVG-charted HTML report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_rows = [
        {"sweep": "density", **m.to_dict()} for m in density_results
    ] + [
        {"sweep": "mobility", **m.to_dict()} for m in mobility_results
    ]

    json_path = out / "sweep_results.json"
    json_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    csv_path = out / "sweep_results.csv"
    fieldnames = [
        "sweep", "protocol", "scenario", "num_vehicles", "max_speed", "duration",
        "packets_generated", "packets_delivered", "packets_dropped",
        "control_packets_sent", "data_transmissions", "pdr",
        "avg_e2e_delay_ms", "p95_e2e_delay_ms", "avg_hop_count",
        "routing_overhead", "throughput_kbps",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in fieldnames})

    html_path = out / "report.html"
    html_path.write_text(_build_html_report(density_results, mobility_results), encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "html": html_path}


def _svg_line_chart(
    title: str,
    x_label: str,
    y_label: str,
    series: dict[str, list[tuple[float, float]]],
    y_max: float | None = None,
) -> str:
    width, height = 520, 290
    pad_l, pad_r, pad_t, pad_b = 58, 20, 36, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_pts = [pt for pts in series.values() for pt in pts]
    if not all_pts:
        return ""
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x_min, x_max = min(xs), max(xs)
    if x_max == x_min:
        x_max = x_min + 1.0
    y_min = 0.0
    if y_max is None:
        y_max = max(ys) * 1.15 if max(ys) > 0 else 1.0

    colors = {"flooding": "#f59e0b", "greedy": "#10b981", "aodv": "#38bdf8"}

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart">',
        f'<text x="{width/2}" y="20" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">{title}</text>',
    ]
    # Grid lines
    for i in range(5):
        gy = pad_t + (i / 4.0) * plot_h
        val = y_max * (1.0 - i / 4.0)
        lines.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width-pad_r}" y2="{gy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{val:.2f}</text>')

    # X ticks
    unique_xs = sorted(set(xs))
    for xv in unique_xs:
        px = sx(xv)
        lines.append(f'<text x="{px:.1f}" y="{height-pad_b+16}" text-anchor="middle" fill="#94a3b8" font-size="10">{xv:g}</text>')

    lines.append(f'<text x="{pad_l + plot_w/2}" y="{height-8}" text-anchor="middle" fill="#cbd5e1" font-size="11">{x_label}</text>')
    lines.append(f'<text x="14" y="{pad_t + plot_h/2}" text-anchor="middle" fill="#cbd5e1" font-size="11" transform="rotate(-90 14 {pad_t + plot_h/2})">{y_label}</text>')

    # Series polylines
    legend_x = pad_l + 8
    for proto, pts in series.items():
        pts_sorted = sorted(pts, key=lambda p: p[0])
        color = colors.get(proto, "#a855f7")
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts_sorted)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        for x, y in pts_sorted:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="{color}"/>')
        lines.append(f'<rect x="{legend_x}" y="{pad_t-16}" width="10" height="10" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{legend_x+14}" y="{pad_t-7}" fill="#cbd5e1" font-size="10">{proto.upper()}</text>')
        legend_x += 82

    lines.append("</svg>")
    return "\n".join(lines)


def _build_html_report(density_results: list[SimMetrics], mobility_results: list[SimMetrics]) -> str:
    def group_by_proto(items: list[SimMetrics], x_attr: str, y_attr: str) -> dict[str, list[tuple[float, float]]]:
        out: dict[str, list[tuple[float, float]]] = {}
        for m in items:
            out.setdefault(m.protocol, []).append((float(getattr(m, x_attr)), float(getattr(m, y_attr))))
        return out

    c1 = _svg_line_chart("Packet Delivery Ratio vs. Node Density", "Vehicles", "PDR", group_by_proto(density_results, "num_vehicles", "pdr"), y_max=1.05)
    c2 = _svg_line_chart("Avg End-to-End Delay vs. Node Density", "Vehicles", "Delay (ms)", group_by_proto(density_results, "num_vehicles", "avg_e2e_delay_ms"))
    c3 = _svg_line_chart("Packet Delivery Ratio vs. Max Speed", "Max Speed (m/s)", "PDR", group_by_proto(mobility_results, "max_speed", "pdr"), y_max=1.05)
    c4 = _svg_line_chart("Avg End-to-End Delay vs. Max Speed", "Max Speed (m/s)", "Delay (ms)", group_by_proto(mobility_results, "max_speed", "avg_e2e_delay_ms"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>VANET Simulator Sweep Report</title>
<style>
  body {{ background:#0f172a; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  p.sub {{ color:#94a3b8; margin:0 0 20px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:18px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px; }}
  svg.chart {{ width:100%; height:auto; display:block; }}
</style>
</head>
<body>
  <h1>VANET V2V Routing Benchmark Report</h1>
  <p class="sub">Comparison of Flooding, Greedy Geographic, and AODV under varying node density and mobility.</p>
  <div class="grid">
    <div class="card">{c1}</div>
    <div class="card">{c2}</div>
    <div class="card">{c3}</div>
    <div class="card">{c4}</div>
  </div>
</body>
</html>
"""
