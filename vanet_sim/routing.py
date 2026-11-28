"""V2V routing protocols: Controlled Flooding, Greedy Geographic, and AODV."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

from vanet_sim.models import Packet, PacketType, SimConfig, Vec2, Vehicle

SendCallback = Callable[[int, Packet], None]
DropCallback = Callable[[Packet, str], None]


@dataclass
class AODVRouteEntry:
    """Routing table entry for reactive AODV protocol."""

    dst_id: int
    next_hop_id: int
    hop_count: int
    seq_num: int
    expires_at: float


class Router(ABC):
    """Base class for per-simulation routing logic."""

    def __init__(
        self,
        config: SimConfig,
        send_fn: SendCallback,
        drop_fn: DropCallback,
        next_packet_id_fn: Callable[[], int],
    ) -> None:
        self.config = config
        self.send_fn = send_fn
        self.drop_fn = drop_fn
        self.next_packet_id = next_packet_id_fn

    @abstractmethod
    def send_data(self, src: Vehicle, dst: Vehicle, packet: Packet, now: float) -> None:
        """Initiate transmission of a newly generated DATA packet."""

    @abstractmethod
    def on_receive(self, node: Vehicle, packet: Packet, now: float, vehicles_by_id: dict[int, Vehicle]) -> Optional[Packet]:
        """Handle an incoming packet at `node`. Returns `packet` if delivered to final destination."""


class FloodingRouter(Router):
    """Controlled Flooding: broadcasts DATA packets once per node up to TTL."""

    def __init__(self, config: SimConfig, send_fn: SendCallback, drop_fn: DropCallback, next_packet_id_fn: Callable[[], int]) -> None:
        super().__init__(config, send_fn, drop_fn, next_packet_id_fn)
        self.seen_packets: dict[int, set[int]] = {}  # node_id -> set of packet_ids

    def send_data(self, src: Vehicle, dst: Vehicle, packet: Packet, now: float) -> None:
        self.seen_packets.setdefault(src.node_id, set()).add(packet.packet_id)
        packet.next_hop_id = None  # broadcast
        packet.prev_hop_id = src.node_id
        packet.path = [src.node_id]
        self.send_fn(src.node_id, packet)

    def on_receive(self, node: Vehicle, packet: Packet, now: float, vehicles_by_id: dict[int, Vehicle]) -> Optional[Packet]:
        if packet.packet_type != PacketType.DATA:
            return None

        seen = self.seen_packets.setdefault(node.node_id, set())
        if packet.packet_id in seen:
            return None
        seen.add(packet.packet_id)

        if node.node_id == packet.dst_id:
            return packet

        if packet.ttl <= 1:
            self.drop_fn(packet, "ttl_expired")
            return None

        fwd = packet.clone_for_forward(forwarder_id=node.node_id, next_hop_id=None)
        self.send_fn(node.node_id, fwd)
        return None


class GreedyRouter(Router):
    """Geographic Greedy Forwarding (GPSR-inspired) using 1-hop neighbor positions."""

    def __init__(self, config: SimConfig, send_fn: SendCallback, drop_fn: DropCallback, next_packet_id_fn: Callable[[], int]) -> None:
        super().__init__(config, send_fn, drop_fn, next_packet_id_fn)
        self.seen_packets: dict[int, set[int]] = {}

    @staticmethod
    def _best_next_hop(node: Vehicle, dst_pos: Vec2, dst_id: int) -> Optional[int]:
        if dst_id in node.neighbors:
            return dst_id
        my_dist = node.pos.distance_to(dst_pos)
        best_id: Optional[int] = None
        best_dist = my_dist
        for nbr_id, nbr in node.neighbors.items():
            d = nbr.pos.distance_to(dst_pos)
            if d < best_dist:
                best_dist = d
                best_id = nbr_id
        return best_id

    def send_data(self, src: Vehicle, dst: Vehicle, packet: Packet, now: float) -> None:
        self.seen_packets.setdefault(src.node_id, set()).add(packet.packet_id)
        next_hop = self._best_next_hop(src, dst.pos, dst.node_id)
        if next_hop is None:
            self.drop_fn(packet, "no_greedy_neighbor")
            return
        packet.next_hop_id = next_hop
        packet.prev_hop_id = src.node_id
        packet.path = [src.node_id]
        self.send_fn(src.node_id, packet)

    def on_receive(self, node: Vehicle, packet: Packet, now: float, vehicles_by_id: dict[int, Vehicle]) -> Optional[Packet]:
        if packet.packet_type != PacketType.DATA:
            return None
        if packet.next_hop_id is not None and packet.next_hop_id != node.node_id:
            return None

        seen = self.seen_packets.setdefault(node.node_id, set())
        if packet.packet_id in seen:
            return None
        seen.add(packet.packet_id)

        if node.node_id == packet.dst_id:
            return packet

        if packet.ttl <= 1:
            self.drop_fn(packet, "ttl_expired")
            return None

        dst_veh = vehicles_by_id.get(packet.dst_id)
        if dst_veh is None:
            self.drop_fn(packet, "no_route")
            return None

        next_hop = self._best_next_hop(node, dst_veh.pos, dst_veh.node_id)
        if next_hop is None:
            self.drop_fn(packet, "local_maximum")
            return None

        fwd = packet.clone_for_forward(forwarder_id=node.node_id, next_hop_id=next_hop)
        self.send_fn(node.node_id, fwd)
        return None


class AODVRouter(Router):
    """Reactive Ad-Hoc On-Demand Distance Vector (AODV) routing protocol."""

    ROUTE_TIMEOUT_S = 5.0

    def __init__(self, config: SimConfig, send_fn: SendCallback, drop_fn: DropCallback, next_packet_id_fn: Callable[[], int]) -> None:
        super().__init__(config, send_fn, drop_fn, next_packet_id_fn)
        self.routes: dict[int, dict[int, AODVRouteEntry]] = {}  # node_id -> {dst_id: entry}
        self.seq_nums: dict[int, int] = {}
        self.rreq_counter: dict[int, int] = {}
        self.seen_rreqs: dict[int, set[tuple[int, int]]] = {}  # node_id -> {(origin_id, rreq_id)}
        self.pending_data: dict[tuple[int, int], list[Packet]] = {}  # (src_id, dst_id) -> [Packet]

    def _get_valid_route(self, node_id: int, dst_id: int, now: float) -> Optional[AODVRouteEntry]:
        table = self.routes.get(node_id)
        if not table:
            return None
        entry = table.get(dst_id)
        if entry is None or entry.expires_at < now:
            if entry is not None:
                del table[dst_id]
            return None
        return entry

    def _update_route(self, node_id: int, dst_id: int, next_hop_id: int, hop_count: int, seq_num: int, now: float) -> None:
        table = self.routes.setdefault(node_id, {})
        existing = table.get(dst_id)
        if (
            existing is None
            or existing.expires_at < now
            or seq_num > existing.seq_num
            or (seq_num == existing.seq_num and hop_count < existing.hop_count)
        ):
            table[dst_id] = AODVRouteEntry(
                dst_id=dst_id,
                next_hop_id=next_hop_id,
                hop_count=hop_count,
                seq_num=seq_num,
                expires_at=now + self.ROUTE_TIMEOUT_S,
            )

    def send_data(self, src: Vehicle, dst: Vehicle, packet: Packet, now: float) -> None:
        route = self._get_valid_route(src.node_id, dst.node_id, now)
        if route is not None and route.next_hop_id in src.neighbors:
            packet.next_hop_id = route.next_hop_id
            packet.prev_hop_id = src.node_id
            packet.path = [src.node_id]
            self.send_fn(src.node_id, packet)
            return

        # Buffer DATA packet and initiate RREQ if not already pending
        key = (src.node_id, dst.node_id)
        queue = self.pending_data.setdefault(key, [])
        already_discovering = len(queue) > 0
        if len(queue) >= 16:
            self.drop_fn(packet, "queue_full")
            return
        queue.append(packet)

        if not already_discovering:
            self._send_rreq(src.node_id, dst.node_id, now)

    def _send_rreq(self, origin_id: int, dst_id: int, now: float) -> None:
        seq = self.seq_nums.get(origin_id, 0) + 1
        self.seq_nums[origin_id] = seq
        rreq_id = self.rreq_counter.get(origin_id, 0) + 1
        self.rreq_counter[origin_id] = rreq_id
        self.seen_rreqs.setdefault(origin_id, set()).add((origin_id, rreq_id))

        rreq = Packet(
            packet_id=self.next_packet_id(),
            src_id=origin_id,
            dst_id=dst_id,
            packet_type=PacketType.RREQ,
            created_at=now,
            ttl=self.config.max_ttl,
            hop_count=0,
            payload_bytes=64,
            next_hop_id=None,
            prev_hop_id=origin_id,
            path=[origin_id],
            seq_num=seq,
            rreq_id=rreq_id,
            origin_id=origin_id,
        )
        self.send_fn(origin_id, rreq)

    def _flush_pending(self, node: Vehicle, dst_id: int, next_hop_id: int) -> None:
        key = (node.node_id, dst_id)
        queued = self.pending_data.pop(key, [])
        for pkt in queued:
            pkt.next_hop_id = next_hop_id
            pkt.prev_hop_id = node.node_id
            pkt.path = [node.node_id]
            self.send_fn(node.node_id, pkt)

    def on_receive(self, node: Vehicle, packet: Packet, now: float, vehicles_by_id: dict[int, Vehicle]) -> Optional[Packet]:
        if packet.packet_type == PacketType.RREQ:
            self._handle_rreq(node, packet, now)
            return None
        if packet.packet_type == PacketType.RREP:
            self._handle_rrep(node, packet, now)
            return None
        if packet.packet_type == PacketType.DATA:
            return self._handle_data(node, packet, now)
        return None

    def _handle_rreq(self, node: Vehicle, packet: Packet, now: float) -> None:
        origin_id = packet.origin_id if packet.origin_id is not None else packet.src_id
        seen = self.seen_rreqs.setdefault(node.node_id, set())
        key = (origin_id, packet.rreq_id)
        if key in seen:
            return
        seen.add(key)

        if packet.prev_hop_id is not None:
            self._update_route(
                node_id=node.node_id,
                dst_id=origin_id,
                next_hop_id=packet.prev_hop_id,
                hop_count=packet.hop_count + 1,
                seq_num=packet.seq_num,
                now=now,
            )

        if node.node_id == packet.dst_id:
            # Destination reached: send unicast RREP back along reverse route
            dst_seq = self.seq_nums.get(node.node_id, 0) + 1
            self.seq_nums[node.node_id] = dst_seq
            reverse = self._get_valid_route(node.node_id, origin_id, now)
            if reverse is None:
                return
            rrep = Packet(
                packet_id=self.next_packet_id(),
                src_id=node.node_id,
                dst_id=origin_id,
                packet_type=PacketType.RREP,
                created_at=now,
                ttl=self.config.max_ttl,
                hop_count=0,
                payload_bytes=64,
                next_hop_id=reverse.next_hop_id,
                prev_hop_id=node.node_id,
                path=[node.node_id],
                seq_num=dst_seq,
                origin_id=packet.dst_id,
            )
            self.send_fn(node.node_id, rrep)
            return

        if packet.ttl <= 1:
            return
        fwd = packet.clone_for_forward(forwarder_id=node.node_id, next_hop_id=None)
        self.send_fn(node.node_id, fwd)

    def _handle_rrep(self, node: Vehicle, packet: Packet, now: float) -> None:
        if packet.next_hop_id is not None and packet.next_hop_id != node.node_id:
            return
        target_dst = packet.origin_id if packet.origin_id is not None else packet.src_id
        if packet.prev_hop_id is not None:
            self._update_route(
                node_id=node.node_id,
                dst_id=target_dst,
                next_hop_id=packet.prev_hop_id,
                hop_count=packet.hop_count + 1,
                seq_num=packet.seq_num,
                now=now,
            )

        if node.node_id == packet.dst_id:
            # Origin received RREP; flush any buffered DATA packets
            if packet.prev_hop_id is not None:
                self._flush_pending(node, target_dst, packet.prev_hop_id)
            return

        if packet.ttl <= 1:
            return
        reverse = self._get_valid_route(node.node_id, packet.dst_id, now)
        if reverse is None:
            return
        fwd = packet.clone_for_forward(forwarder_id=node.node_id, next_hop_id=reverse.next_hop_id)
        self.send_fn(node.node_id, fwd)

    def _handle_data(self, node: Vehicle, packet: Packet, now: float) -> Optional[Packet]:
        if packet.next_hop_id is not None and packet.next_hop_id != node.node_id:
            return None
        if node.node_id == packet.dst_id:
            return packet
        if packet.ttl <= 1:
            self.drop_fn(packet, "ttl_expired")
            return None

        route = self._get_valid_route(node.node_id, packet.dst_id, now)
        if route is None or route.next_hop_id not in node.neighbors:
            self.drop_fn(packet, "no_route")
            return None

        fwd = packet.clone_for_forward(forwarder_id=node.node_id, next_hop_id=route.next_hop_id)
        self.send_fn(node.node_id, fwd)
        return None


def create_router(
    config: SimConfig,
    send_fn: SendCallback,
    drop_fn: DropCallback,
    next_packet_id_fn: Callable[[], int],
) -> Router:
    """Factory returning the configured routing protocol."""
    proto = config.protocol.lower()
    if proto == "flooding":
        return FloodingRouter(config, send_fn, drop_fn, next_packet_id_fn)
    if proto == "greedy":
        return GreedyRouter(config, send_fn, drop_fn, next_packet_id_fn)
    if proto == "aodv":
        return AODVRouter(config, send_fn, drop_fn, next_packet_id_fn)
    raise ValueError(f"Unknown protocol: {config.protocol!r}. Expected 'flooding', 'greedy', or 'aodv'.")
