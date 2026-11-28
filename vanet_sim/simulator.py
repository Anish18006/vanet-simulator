"""Core discrete-time VANET simulation engine."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

from vanet_sim.channel import WirelessChannel
from vanet_sim.mobility import create_mobility_model
from vanet_sim.models import (
    NeighborInfo,
    Packet,
    PacketType,
    SimConfig,
    SimMetrics,
    TransmissionEvent,
    Vehicle,
)
from vanet_sim.routing import create_router


@dataclass(order=True)
class _ScheduledTx:
    deliver_at: float
    seq: int
    sender_id: int = field(compare=False)
    packet: Packet = field(compare=False)


class VANETSimulator:
    """Simulates V2V communication, wireless channel effects, and multi-hop routing."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.mobility = create_mobility_model(config)
        self.channel = WirelessChannel(config, self.rng)
        self.vehicles: list[Vehicle] = self.mobility.initialize(config, self.rng)
        self.vehicles_by_id: dict[int, Vehicle] = {v.node_id: v for v in self.vehicles}

        self.now: float = 0.0
        self._packet_seq: int = 0
        self._tx_seq: int = 0
        self._tx_queue: list[_ScheduledTx] = []

        self.router = create_router(
            config=config,
            send_fn=self._schedule_transmission,
            drop_fn=self._record_drop,
            next_packet_id_fn=self._next_packet_id,
        )

        # Telemetry & metrics state
        self._vehicle_hello_at: dict[int, float] = {
            v.node_id: self.rng.uniform(0.0, config.hello_interval_s)
            for v in self.vehicles
        }
        self._next_data_at: float = 0.25
        self.generated_packets: set[int] = set()
        self.delivered_packets: dict[int, tuple[float, int]] = {}  # packet_id -> (delay_s, hop_count)
        self.drop_reasons: dict[str, int] = {}
        self.dropped_packet_ids: set[int] = set()
        self.control_packets_sent: int = 0
        self.data_transmissions: int = 0
        self.recent_events: list[TransmissionEvent] = []

    def _next_packet_id(self) -> int:
        self._packet_seq += 1
        return self._packet_seq

    def _schedule_transmission(self, sender_id: int, packet: Packet) -> None:
        if packet.packet_type == PacketType.DATA:
            self.data_transmissions += 1
        else:
            self.control_packets_sent += 1

        delay = self.channel.transmission_delay_s(packet.payload_bytes, 100.0)
        self._tx_seq += 1
        heapq.heappush(
            self._tx_queue,
            _ScheduledTx(
                deliver_at=self.now + delay,
                seq=self._tx_seq,
                sender_id=sender_id,
                packet=packet,
            ),
        )

    def _record_drop(self, packet: Packet, reason: str) -> None:
        if packet.packet_type != PacketType.DATA:
            return
        if packet.packet_id in self.delivered_packets or packet.packet_id in self.dropped_packet_ids:
            return
        self.dropped_packet_ids.add(packet.packet_id)
        self.drop_reasons[reason] = self.drop_reasons.get(reason, 0) + 1

    def _broadcast_due_hellos(self) -> None:
        for veh in self.vehicles:
            due_at = self._vehicle_hello_at[veh.node_id]
            if self.now >= due_at:
                hello = Packet(
                    packet_id=self._next_packet_id(),
                    src_id=veh.node_id,
                    dst_id=-1,
                    packet_type=PacketType.HELLO,
                    created_at=self.now,
                    ttl=1,
                    payload_bytes=48,
                    next_hop_id=None,
                    prev_hop_id=veh.node_id,
                )
                self._schedule_transmission(veh.node_id, hello)
                self._vehicle_hello_at[veh.node_id] = due_at + self.config.hello_interval_s

    def _purge_stale_neighbors(self) -> None:
        cutoff = self.now - self.config.neighbor_timeout_s
        for veh in self.vehicles:
            stale = [nid for nid, info in veh.neighbors.items() if info.last_seen < cutoff]
            for nid in stale:
                del veh.neighbors[nid]

    def _generate_data_traffic(self) -> None:
        if len(self.vehicles) < 2:
            return
        src, dst = self.rng.sample(self.vehicles, 2)
        pkt_id = self._next_packet_id()
        self.generated_packets.add(pkt_id)
        pkt = Packet(
            packet_id=pkt_id,
            src_id=src.node_id,
            dst_id=dst.node_id,
            packet_type=PacketType.DATA,
            created_at=self.now,
            ttl=self.config.max_ttl,
            hop_count=0,
            payload_bytes=self.config.payload_bytes,
        )
        self.router.send_data(src, dst, pkt, self.now)

    def _process_due_transmissions(self) -> None:
        # Collect all transmissions due in this tick to model co-channel interference
        due: list[_ScheduledTx] = []
        while self._tx_queue and self._tx_queue[0].deliver_at <= self.now:
            due.append(heapq.heappop(self._tx_queue))

        if not due:
            return

        active_senders = [self.vehicles_by_id[item.sender_id] for item in due if item.sender_id in self.vehicles_by_id]

        for item in due:
            sender = self.vehicles_by_id.get(item.sender_id)
            if sender is None:
                continue
            pkt = item.packet

            # Determine target receivers (unicast vs broadcast)
            if pkt.next_hop_id is not None:
                target = self.vehicles_by_id.get(pkt.next_hop_id)
                receivers = [target] if target is not None else []
            else:
                receivers = [
                    v for v in self.vehicles
                    if v.node_id != sender.node_id
                    and sender.pos.distance_to(v.pos) <= self.config.max_range_m
                ]

            for rx in receivers:
                res = self.channel.evaluate_transmission(sender, rx, active_senders)
                if pkt.packet_type != PacketType.HELLO:
                    self.recent_events.append(
                        TransmissionEvent(
                            time=self.now,
                            sender_id=sender.node_id,
                            receiver_id=rx.node_id,
                            packet_id=pkt.packet_id,
                            packet_type=pkt.packet_type.value,
                            success=res.success,
                            distance_m=res.distance_m,
                            snr_db=res.snr_db,
                            drop_reason=res.drop_reason,
                        )
                    )

                if not res.success:
                    # For unicast DATA, link-layer failure drops the packet
                    if pkt.next_hop_id is not None and pkt.packet_type == PacketType.DATA:
                        self._record_drop(pkt, res.drop_reason or "channel_error")
                    continue

                if pkt.packet_type == PacketType.HELLO:
                    rx.neighbors[sender.node_id] = NeighborInfo(
                        node_id=sender.node_id,
                        pos=sender.pos,
                        vel=sender.vel,
                        last_seen=self.now,
                    )
                    continue

                delivered = self.router.on_receive(rx, pkt, self.now, self.vehicles_by_id)
                if delivered is not None and delivered.packet_id not in self.delivered_packets:
                    e2e_delay = max(0.0, self.now - delivered.created_at)
                    self.delivered_packets[delivered.packet_id] = (e2e_delay, delivered.hop_count + 1)

    def step(self) -> list[TransmissionEvent]:
        """Advance the simulation by one `dt` tick and return events from this tick."""
        self.recent_events = []
        self.mobility.step(self.vehicles, self.config.dt, self.rng)
        self._purge_stale_neighbors()
        self._broadcast_due_hellos()

        # Stop generating new traffic in the final 1.5s so in-flight packets can drain
        if self.now <= self.config.duration - 1.5 and self.now >= self._next_data_at:
            self._generate_data_traffic()
            interval = 1.0 / max(self.config.packet_rate_hz, 0.1)
            self._next_data_at += interval

        self._process_due_transmissions()
        self.now += self.config.dt
        return self.recent_events

    def run(self) -> SimMetrics:
        """Run the full simulation for `config.duration` seconds and return metrics."""
        steps = int(math.ceil(self.config.duration / self.config.dt))
        for _ in range(steps):
            self.step()
        return self.get_metrics()

    def get_metrics(self) -> SimMetrics:
        """Compute current aggregated performance metrics."""
        gen = len(self.generated_packets)
        deliv = len(self.delivered_packets)
        pdr = (deliv / gen) if gen > 0 else 0.0

        delays_ms = sorted(d * 1000.0 for d, _ in self.delivered_packets.values())
        avg_delay_ms = (sum(delays_ms) / len(delays_ms)) if delays_ms else 0.0
        p95_idx = int(0.95 * (len(delays_ms) - 1)) if delays_ms else 0
        p95_delay_ms = delays_ms[p95_idx] if delays_ms else 0.0

        hops = [h for _, h in self.delivered_packets.values()]
        avg_hops = (sum(hops) / len(hops)) if hops else 0.0

        overhead = (self.control_packets_sent / deliv) if deliv > 0 else float(self.control_packets_sent)
        elapsed = max(self.now, self.config.dt)
        throughput_kbps = (deliv * self.config.payload_bytes * 8.0) / (elapsed * 1000.0)

        return SimMetrics(
            protocol=self.config.protocol,
            scenario=self.config.scenario,
            num_vehicles=self.config.num_vehicles,
            max_speed=self.config.max_speed,
            duration=self.config.duration,
            packets_generated=gen,
            packets_delivered=deliv,
            packets_dropped=gen - deliv,
            control_packets_sent=self.control_packets_sent,
            data_transmissions=self.data_transmissions,
            pdr=pdr,
            avg_e2e_delay_ms=avg_delay_ms,
            p95_e2e_delay_ms=p95_delay_ms,
            avg_hop_count=avg_hops,
            routing_overhead=overhead,
            throughput_kbps=throughput_kbps,
            drop_reasons=dict(self.drop_reasons),
        )

    def snapshot(self) -> dict:
        """Return a JSON-serializable snapshot of vehicles, links, events, and metrics."""
        links: list[list[int]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for v in self.vehicles:
            for nbr_id in v.neighbors:
                pair = (min(v.node_id, nbr_id), max(v.node_id, nbr_id))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    links.append([pair[0], pair[1]])

        return {
            "time": round(self.now, 3),
            "area_width": self.config.area_width,
            "area_height": self.config.area_height,
            "scenario": self.config.scenario,
            "protocol": self.config.protocol,
            "vehicles": [
                {
                    "id": v.node_id,
                    "x": round(v.pos.x, 2),
                    "y": round(v.pos.y, 2),
                    "vx": round(v.vel.x, 2),
                    "vy": round(v.vel.y, 2),
                    "speed": round(v.speed, 2),
                    "neighbors": len(v.neighbors),
                }
                for v in self.vehicles
            ],
            "links": links,
            "events": [
                {
                    "src": e.sender_id,
                    "dst": e.receiver_id,
                    "type": e.packet_type,
                    "ok": e.success,
                    "snr": round(e.snr_db, 1),
                    "reason": e.drop_reason,
                }
                for e in self.recent_events[-120:]
            ],
            "metrics": self.get_metrics().to_dict(),
        }
