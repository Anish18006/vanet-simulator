"""Core data structures and configuration for the VANET simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class PacketType(str, Enum):
    """Types of packets exchanged over the V2V wireless channel."""

    DATA = "DATA"
    HELLO = "HELLO"
    RREQ = "RREQ"
    RREP = "RREP"
    RERR = "RERR"


@dataclass
class Vec2:
    """2D vector for positions and velocities in meters / m/s."""

    x: float
    y: float

    def distance_to(self, other: Vec2) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)


@dataclass
class Packet:
    """Represents a network packet traversing the VANET."""

    packet_id: int
    src_id: int
    dst_id: int  # -1 indicates broadcast
    packet_type: PacketType
    created_at: float
    ttl: int = 16
    hop_count: int = 0
    payload_bytes: int = 512
    next_hop_id: Optional[int] = None  # None indicates broadcast
    prev_hop_id: Optional[int] = None
    path: list[int] = field(default_factory=list)
    # Routing control fields (used by AODV / Flooding)
    seq_num: int = 0
    rreq_id: int = 0
    origin_id: Optional[int] = None

    def clone_for_forward(self, forwarder_id: int, next_hop_id: Optional[int]) -> Packet:
        """Return a copy of the packet incremented by one hop."""
        return Packet(
            packet_id=self.packet_id,
            src_id=self.src_id,
            dst_id=self.dst_id,
            packet_type=self.packet_type,
            created_at=self.created_at,
            ttl=self.ttl - 1,
            hop_count=self.hop_count + 1,
            payload_bytes=self.payload_bytes,
            next_hop_id=next_hop_id,
            prev_hop_id=forwarder_id,
            path=[*self.path, forwarder_id],
            seq_num=self.seq_num,
            rreq_id=self.rreq_id,
            origin_id=self.origin_id,
        )


@dataclass
class NeighborInfo:
    """1-hop neighbor state learned from periodic HELLO beacons."""

    node_id: int
    pos: Vec2
    vel: Vec2
    last_seen: float


@dataclass
class Vehicle:
    """Simulated vehicle node with mobility state and wireless interface."""

    node_id: int
    pos: Vec2
    vel: Vec2
    lane_id: int = 0
    direction: int = 1  # +1 or -1 along primary axis, or heading index
    desired_speed: float = 20.0
    heading_rad: float = 0.0
    tx_power_dbm: float = 20.0
    neighbors: dict[int, NeighborInfo] = field(default_factory=dict)

    @property
    def speed(self) -> float:
        return math.hypot(self.vel.x, self.vel.y)


@dataclass
class TransmissionEvent:
    """Record of a single-hop wireless transmission attempt for telemetry & UI."""

    time: float
    sender_id: int
    receiver_id: int
    packet_id: int
    packet_type: str
    success: bool
    distance_m: float
    snr_db: float
    drop_reason: Optional[str] = None


@dataclass
class SimConfig:
    """Simulation parameters for mobility, channel, traffic, and routing."""

    scenario: str = "highway"  # "highway" | "urban_grid"
    protocol: str = "greedy"  # "flooding" | "greedy" | "aodv"
    area_width: float = 1200.0
    area_height: float = 400.0
    num_vehicles: int = 40
    min_speed: float = 12.0  # m/s (~43 km/h)
    max_speed: float = 30.0  # m/s (~108 km/h)
    dt: float = 0.05  # seconds per tick
    duration: float = 30.0  # total simulation seconds
    # IEEE 802.11p / DSRC Wireless Channel parameters
    tx_power_dbm: float = 20.0  # 100 mW
    freq_ghz: float = 5.9
    path_loss_exp: float = 2.4
    shadowing_std_db: float = 3.5
    noise_floor_dbm: float = -95.0
    snr_threshold_db: float = 10.0
    max_range_m: float = 300.0
    bitrate_mbps: float = 6.0
    # Traffic & Protocol parameters
    packet_rate_hz: float = 4.0  # new V2V data flows generated per second
    payload_bytes: int = 512
    hello_interval_s: float = 0.5
    neighbor_timeout_s: float = 1.6
    max_ttl: int = 16
    seed: int = 42


@dataclass
class SimMetrics:
    """Aggregated network performance metrics from a simulation run."""

    protocol: str
    scenario: str
    num_vehicles: int
    max_speed: float
    duration: float
    packets_generated: int
    packets_delivered: int
    packets_dropped: int
    control_packets_sent: int
    data_transmissions: int
    pdr: float
    avg_e2e_delay_ms: float
    p95_e2e_delay_ms: float
    avg_hop_count: float
    routing_overhead: float
    throughput_kbps: float
    drop_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "scenario": self.scenario,
            "num_vehicles": self.num_vehicles,
            "max_speed": self.max_speed,
            "duration": self.duration,
            "packets_generated": self.packets_generated,
            "packets_delivered": self.packets_delivered,
            "packets_dropped": self.packets_dropped,
            "control_packets_sent": self.control_packets_sent,
            "data_transmissions": self.data_transmissions,
            "pdr": round(self.pdr, 4),
            "avg_e2e_delay_ms": round(self.avg_e2e_delay_ms, 3),
            "p95_e2e_delay_ms": round(self.p95_e2e_delay_ms, 3),
            "avg_hop_count": round(self.avg_hop_count, 3),
            "routing_overhead": round(self.routing_overhead, 3),
            "throughput_kbps": round(self.throughput_kbps, 3),
            "drop_reasons": dict(self.drop_reasons),
        }
