"""Command-line interface for the VANET V2V Simulator."""

from __future__ import annotations

import argparse
import json

from vanet_sim.experiments import export_results, run_density_sweep, run_mobility_sweep
from vanet_sim.models import SimConfig
from vanet_sim.server import run_server
from vanet_sim.simulator import VANETSimulator


def main() -> None:
    parser = argparse.ArgumentParser(description="Vehicular Ad-Hoc Network (VANET) V2V Simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single VANET simulation and print metrics")
    p_run.add_argument("--scenario", choices=["highway", "urban_grid"], default="highway")
    p_run.add_argument("--protocol", choices=["flooding", "greedy", "aodv"], default="greedy")
    p_run.add_argument("--vehicles", type=int, default=40)
    p_run.add_argument("--max-speed", type=float, default=30.0)
    p_run.add_argument("--duration", type=float, default=25.0)
    p_run.add_argument("--seed", type=int, default=42)

    p_sweep = sub.add_parser("sweep", help="Run density & mobility sweeps across all protocols")
    p_sweep.add_argument("--scenario", choices=["highway", "urban_grid"], default="highway")
    p_sweep.add_argument("--duration", type=float, default=20.0)
    p_sweep.add_argument("--out", default="results")

    p_serve = sub.add_parser("serve", help="Launch real-time interactive web visualizer")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()

    if args.command == "run":
        cfg = SimConfig(
            scenario=args.scenario,
            protocol=args.protocol,
            num_vehicles=args.vehicles,
            max_speed=args.max_speed,
            duration=args.duration,
            seed=args.seed,
        )
        metrics = VANETSimulator(cfg).run()
        print(json.dumps(metrics.to_dict(), indent=2))

    elif args.command == "sweep":
        print("Running node density sweep...")
        density_res = run_density_sweep(scenario=args.scenario, duration=args.duration)
        print("Running mobility (speed) sweep...")
        mobility_res = run_mobility_sweep(scenario=args.scenario, duration=args.duration)
        paths = export_results(density_res, mobility_res, output_dir=args.out)
        print(f"Exported CSV:  {paths['csv']}")
        print(f"Exported JSON: {paths['json']}")
        print(f"Exported HTML: {paths['html']}")

    elif args.command == "serve":
        run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
