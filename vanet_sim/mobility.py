"""Vehicle mobility models for highway and urban grid traffic scenarios."""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod

from vanet_sim.models import SimConfig, Vec2, Vehicle


class MobilityModel(ABC):
    """Base interface for VANET vehicle mobility models."""

    @abstractmethod
    def initialize(self, config: SimConfig, rng: random.Random) -> list[Vehicle]:
        """Create and place initial vehicles."""

    @abstractmethod
    def step(self, vehicles: list[Vehicle], dt: float, rng: random.Random) -> None:
        """Advance vehicle positions and velocities by dt seconds."""


class HighwayMobility(MobilityModel):
    """Multi-lane bidirectional highway with IDM-inspired car-following."""

    def __init__(self, area_width: float, area_height: float, num_lanes_per_dir: int = 2) -> None:
        self.area_width = area_width
        self.area_height = area_height
        self.num_lanes_per_dir = num_lanes_per_dir
        self.lane_width = 4.0
        self.lane_ys: list[float] = []
        self.lane_dirs: list[int] = []

        center_y = area_height / 2.0
        # Eastbound lanes (below center), Westbound lanes (above center)
        for i in range(num_lanes_per_dir):
            self.lane_ys.append(center_y + 10.0 + i * 16.0)
            self.lane_dirs.append(1)
        for i in range(num_lanes_per_dir):
            self.lane_ys.append(center_y - 10.0 - i * 16.0)
            self.lane_dirs.append(-1)

    def initialize(self, config: SimConfig, rng: random.Random) -> list[Vehicle]:
        vehicles: list[Vehicle] = []
        total_lanes = len(self.lane_ys)
        for idx in range(config.num_vehicles):
            lane = idx % total_lanes
            direction = self.lane_dirs[lane]
            y = self.lane_ys[lane]
            x = rng.uniform(0.0, self.area_width)
            desired_speed = rng.uniform(config.min_speed, config.max_speed)
            vx = direction * desired_speed
            vehicles.append(
                Vehicle(
                    node_id=idx,
                    pos=Vec2(x, y),
                    vel=Vec2(vx, 0.0),
                    lane_id=lane,
                    direction=direction,
                    desired_speed=desired_speed,
                    heading_rad=0.0 if direction > 0 else math.pi,
                    tx_power_dbm=config.tx_power_dbm,
                )
            )
        return vehicles

    def step(self, vehicles: list[Vehicle], dt: float, rng: random.Random) -> None:
        # Group vehicles by lane to compute car-following gaps
        by_lane: dict[int, list[Vehicle]] = {}
        for v in vehicles:
            by_lane.setdefault(v.lane_id, []).append(v)

        safe_gap_m = 18.0
        max_accel = 2.5
        max_decel = 4.5

        for lane_id, lane_vehicles in by_lane.items():
            direction = self.lane_dirs[lane_id]
            lane_vehicles.sort(key=lambda veh: veh.pos.x, reverse=(direction < 0))
            count = len(lane_vehicles)
            for i, veh in enumerate(lane_vehicles):
                current_speed = abs(veh.vel.x)
                accel = max_accel * (1.0 - (current_speed / max(veh.desired_speed, 0.1)) ** 2)

                if count > 1:
                    leader = lane_vehicles[(i + 1) % count]
                    if direction > 0:
                        gap = (leader.pos.x - veh.pos.x) % self.area_width
                    else:
                        gap = (veh.pos.x - leader.pos.x) % self.area_width
                    if gap < safe_gap_m:
                        # Brake proportionally to gap deficit
                        accel = -max_decel * (1.0 - gap / safe_gap_m)

                # Small stochastic speed perturbation
                accel += rng.gauss(0.0, 0.35)
                new_speed = max(2.0, min(veh.desired_speed * 1.15, current_speed + accel * dt))
                veh.vel = Vec2(direction * new_speed, 0.0)
                veh.pos = Vec2((veh.pos.x + veh.vel.x * dt) % self.area_width, self.lane_ys[lane_id])


class UrbanGridMobility(MobilityModel):
    """Manhattan-grid urban mobility with intersections and stochastic turns."""

    def __init__(self, area_width: float, area_height: float, grid_spacing: float = 200.0) -> None:
        self.area_width = area_width
        self.area_height = area_height
        self.grid_spacing = grid_spacing
        self.x_roads = [
            x for x in self._road_coords(area_width, grid_spacing)
        ]
        self.y_roads = [
            y for y in self._road_coords(area_height, grid_spacing)
        ]

    @staticmethod
    def _road_coords(limit: float, spacing: float) -> list[float]:
        coords = []
        pos = spacing / 2.0
        while pos < limit - 20.0:
            coords.append(pos)
            pos += spacing
        return coords or [limit / 2.0]

    def initialize(self, config: SimConfig, rng: random.Random) -> list[Vehicle]:
        vehicles: list[Vehicle] = []
        for idx in range(config.num_vehicles):
            desired_speed = rng.uniform(config.min_speed, config.max_speed)
            horizontal = rng.random() < 0.5
            if horizontal:
                y = rng.choice(self.y_roads)
                x = rng.uniform(20.0, self.area_width - 20.0)
                direction = rng.choice([-1, 1])
                vel = Vec2(direction * desired_speed, 0.0)
                heading = 0.0 if direction > 0 else math.pi
            else:
                x = rng.choice(self.x_roads)
                y = rng.uniform(20.0, self.area_height - 20.0)
                direction = rng.choice([-1, 1])
                vel = Vec2(0.0, direction * desired_speed)
                heading = math.pi / 2.0 if direction > 0 else -math.pi / 2.0

            vehicles.append(
                Vehicle(
                    node_id=idx,
                    pos=Vec2(x, y),
                    vel=vel,
                    lane_id=0,
                    direction=direction,
                    desired_speed=desired_speed,
                    heading_rad=heading,
                    tx_power_dbm=config.tx_power_dbm,
                )
            )
        return vehicles

    def step(self, vehicles: list[Vehicle], dt: float, rng: random.Random) -> None:
        snap_tol = 6.0
        for veh in vehicles:
            next_x = veh.pos.x + veh.vel.x * dt
            next_y = veh.pos.y + veh.vel.y * dt

            # Bounce cleanly at simulation boundaries
            if next_x < 10.0 or next_x > self.area_width - 10.0:
                veh.vel = Vec2(-veh.vel.x, veh.vel.y)
                next_x = max(10.0, min(self.area_width - 10.0, next_x))
            if next_y < 10.0 or next_y > self.area_height - 10.0:
                veh.vel = Vec2(veh.vel.x, -veh.vel.y)
                next_y = max(10.0, min(self.area_height - 10.0, next_y))

            veh.pos = Vec2(next_x, next_y)

            # At intersections, probabilistically turn onto perpendicular road
            near_x = min(self.x_roads, key=lambda rx: abs(rx - veh.pos.x))
            near_y = min(self.y_roads, key=lambda ry: abs(ry - veh.pos.y))
            if abs(veh.pos.x - near_x) < snap_tol and abs(veh.pos.y - near_y) < snap_tol:
                if rng.random() < 0.15:
                    speed = veh.desired_speed
                    if abs(veh.vel.x) > 0.1:
                        # Turn vertical
                        sign = rng.choice([-1, 1])
                        veh.pos = Vec2(near_x, veh.pos.y)
                        veh.vel = Vec2(0.0, sign * speed)
                        veh.heading_rad = math.pi / 2.0 if sign > 0 else -math.pi / 2.0
                    else:
                        # Turn horizontal
                        sign = rng.choice([-1, 1])
                        veh.pos = Vec2(veh.pos.x, near_y)
                        veh.vel = Vec2(sign * speed, 0.0)
                        veh.heading_rad = 0.0 if sign > 0 else math.pi


def create_mobility_model(config: SimConfig) -> MobilityModel:
    """Factory returning the configured mobility model."""
    if config.scenario == "highway":
        return HighwayMobility(config.area_width, config.area_height)
    if config.scenario == "urban_grid":
        return UrbanGridMobility(config.area_width, config.area_height)
    raise ValueError(f"Unknown scenario: {config.scenario!r}. Expected 'highway' or 'urban_grid'.")
