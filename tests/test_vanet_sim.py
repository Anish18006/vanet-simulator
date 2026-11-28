"""Unit and integration tests for the VANET simulator."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from vanet_sim.channel import WirelessChannel
from vanet_sim.experiments import export_results, run_density_sweep, run_mobility_sweep
from vanet_sim.mobility import HighwayMobility, UrbanGridMobility
from vanet_sim.models import SimConfig, Vec2, Vehicle
from vanet_sim.simulator import VANETSimulator


class TestMobility(unittest.TestCase):
    def test_highway_mobility_bounds_and_motion(self) -> None:
        cfg = SimConfig(scenario="highway", num_vehicles=20, area_width=1000.0, area_height=400.0, seed=7)
        rng = random.Random(cfg.seed)
        mob = HighwayMobility(cfg.area_width, cfg.area_height)
        vehicles = mob.initialize(cfg, rng)
        self.assertEqual(len(vehicles), 20)
        initial_xs = [v.pos.x for v in vehicles]
        for _ in range(10):
            mob.step(vehicles, 0.1, rng)
        for v in vehicles:
            self.assertGreaterEqual(v.pos.x, 0.0)
            self.assertLess(v.pos.x, cfg.area_width)
        self.assertNotEqual(initial_xs, [v.pos.x for v in vehicles])

    def test_urban_grid_mobility_bounds(self) -> None:
        cfg = SimConfig(scenario="urban_grid", num_vehicles=25, area_width=800.0, area_height=600.0, seed=9)
        rng = random.Random(cfg.seed)
        mob = UrbanGridMobility(cfg.area_width, cfg.area_height)
        vehicles = mob.initialize(cfg, rng)
        self.assertEqual(len(vehicles), 25)
        for _ in range(20):
            mob.step(vehicles, 0.1, rng)
        for v in vehicles:
            self.assertGreaterEqual(v.pos.x, 10.0)
            self.assertLessEqual(v.pos.x, cfg.area_width - 10.0)
            self.assertGreaterEqual(v.pos.y, 10.0)
            self.assertLessEqual(v.pos.y, cfg.area_height - 10.0)


class TestWirelessChannel(unittest.TestCase):
    def test_out_of_range_fails(self) -> None:
        cfg = SimConfig(max_range_m=250.0, shadowing_std_db=0.0)
        ch = WirelessChannel(cfg, random.Random(1))
        tx = Vehicle(node_id=0, pos=Vec2(0.0, 0.0), vel=Vec2(0.0, 0.0))
        rx = Vehicle(node_id=1, pos=Vec2(300.0, 0.0), vel=Vec2(0.0, 0.0))
        res = ch.evaluate_transmission(tx, rx, [])
        self.assertFalse(res.success)
        self.assertEqual(res.drop_reason, "out_of_range")

    def test_close_range_succeeds_and_delay_positive(self) -> None:
        cfg = SimConfig(max_range_m=300.0, shadowing_std_db=0.0)
        ch = WirelessChannel(cfg, random.Random(1))
        tx = Vehicle(node_id=0, pos=Vec2(0.0, 0.0), vel=Vec2(0.0, 0.0))
        rx = Vehicle(node_id=1, pos=Vec2(80.0, 0.0), vel=Vec2(0.0, 0.0))
        res = ch.evaluate_transmission(tx, rx, [])
        self.assertTrue(res.success)
        self.assertGreater(res.snr_db, cfg.snr_threshold_db)
        self.assertGreater(ch.transmission_delay_s(512, 80.0), 0.0)


class TestSimulatorAndProtocols(unittest.TestCase):
    def test_all_protocols_deliver_packets(self) -> None:
        for proto in ("flooding", "greedy", "aodv"):
            with self.subTest(protocol=proto):
                cfg = SimConfig(
                    scenario="highway",
                    protocol=proto,
                    num_vehicles=45,
                    duration=10.0,
                    packet_rate_hz=4.0,
                    seed=123,
                )
                metrics = VANETSimulator(cfg).run()
                self.assertGreater(metrics.packets_generated, 10)
                self.assertGreater(metrics.packets_delivered, 0)
                self.assertGreater(metrics.pdr, 0.0)
                self.assertLessEqual(metrics.pdr, 1.0)
                self.assertGreater(metrics.avg_e2e_delay_ms, 0.0)

    def test_snapshot_structure(self) -> None:
        sim = VANETSimulator(SimConfig(num_vehicles=15, duration=5.0, seed=5))
        sim.step()
        snap = sim.snapshot()
        self.assertEqual(len(snap["vehicles"]), 15)
        self.assertIn("metrics", snap)
        self.assertIn("pdr", snap["metrics"])


class TestExperiments(unittest.TestCase):
    def test_sweeps_and_export(self) -> None:
        d_res = run_density_sweep(densities=(15, 30), protocols=("greedy",), duration=5.0, seed=11)
        m_res = run_mobility_sweep(speeds=(15.0, 30.0), protocols=("greedy",), num_vehicles=25, duration=5.0, seed=11)
        self.assertEqual(len(d_res), 2)
        self.assertEqual(len(m_res), 2)
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_results(d_res, m_res, output_dir=Path(tmp))
            self.assertTrue(paths["csv"].exists())
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["html"].exists())


if __name__ == "__main__":
    unittest.main()
