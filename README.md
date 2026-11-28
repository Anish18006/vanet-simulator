# Vehicular Ad-Hoc Network (VANET) Simulator

A zero-dependency Python 3.12 simulator for **Vehicle-to-Vehicle (V2V)** communication over dynamic ad-hoc networks. It models IEEE 802.11p / DSRC wireless channel effects, multi-hop packet propagation, and vehicle mobility to evaluate **Packet Delivery Ratio (PDR)**, **End-to-End Delay**, **Hop Count**, and **Control Overhead** across routing protocols.

## Features

- **Mobility Scenarios** ([`vanet_sim/mobility.py`](vanet_sim/mobility.py))
  - **Multi-Lane Highway**: Bidirectional highway with IDM-inspired car-following and safe-gap braking.
  - **Urban Grid (Manhattan)**: Orthogonal street grid with intersections and stochastic turns.
- **Wireless Channel Model** ([`vanet_sim/channel.py`](vanet_sim/channel.py))
  - 5.9 GHz Friis reference path loss, log-distance path-loss exponent, log-normal shadowing, co-channel interference (SINR), thermal noise floor, and MAC/serialization/propagation delays.
- **V2V Routing Protocols** ([`vanet_sim/routing.py`](vanet_sim/routing.py))
  - **Controlled Flooding**: Broadcast-based multi-hop propagation with duplicate suppression and TTL.
  - **Greedy Geographic Forwarding (GPSR-inspired)**: 1-hop HELLO beaconing + closest-to-destination next-hop selection.
  - **AODV (Reactive)**: On-demand `RREQ`/`RREP` route discovery, sequence numbers, reverse-path setup, and packet buffering.
- **Parameter Sweeps & Reporting** ([`vanet_sim/experiments.py`](vanet_sim/experiments.py))
  - Automated sweeps across **node density** and **vehicle speed**, exporting CSV, JSON, and a standalone SVG-charted HTML report.
- **Real-Time Interactive Web Visualizer** ([`vanet_sim/server.py`](vanet_sim/server.py), [`web/index.html`](web/index.html))
  - Live HTML5 Canvas view of vehicles, 1-hop V2V links, successful hops, and channel/SNR drops.

## Quick Start

```bash
# Run a single simulation
python main.py run --scenario highway --protocol greedy --vehicles 40 --max-speed 30 --duration 25

# Run density & mobility sweeps and generate CSV, JSON, and HTML report
python main.py sweep --scenario highway --duration 20 --out results

# Launch the real-time interactive web visualizer (http://127.0.0.1:8765)
python main.py serve
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```text
vanet-simulator/
├── main.py                  # CLI entry point (run, sweep, serve)
├── pyproject.toml           # Project metadata
├── vanet_sim/
│   ├── models.py            # Vehicle, Packet, SimConfig, SimMetrics
│   ├── mobility.py          # HighwayMobility & UrbanGridMobility
│   ├── channel.py           # 5.9 GHz path loss, shadowing, SINR & delay
│   ├── routing.py           # FloodingRouter, GreedyRouter, AODVRouter
│   ├── simulator.py         # Discrete-time event-driven V2V engine
│   ├── experiments.py       # Density & mobility sweeps + SVG/HTML report
│   └── server.py            # Built-in HTTP server for the web UI
├── web/
│   └── index.html           # Interactive HTML5 Canvas visualizer
└── tests/
    └── test_vanet_sim.py    # Unit and integration tests
```
