"""IEEE 802.11p / DSRC wireless channel model with path loss, shadowing, and interference."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from vanet_sim.models import SimConfig, Vehicle


@dataclass
class ChannelResult:
    """Outcome of a single-hop wireless transmission attempt."""

    success: bool
    distance_m: float
    rx_power_dbm: float
    snr_db: float
    drop_reason: str | None = None


class WirelessChannel:
    """Models 5.9 GHz V2V propagation: log-distance path loss, log-normal shadowing, and SINR."""

    def __init__(self, config: SimConfig, rng: random.Random) -> None:
        self.config = config
        self.rng = rng
        # Reference path loss at d0 = 1.0 m using Friis free-space formula
        wavelength_m = 3e8 / (config.freq_ghz * 1e9)
        self.pl_d0_db = 20.0 * math.log10(4.0 * math.pi * 1.0 / wavelength_m)

    def received_power_dbm(self, tx_power_dbm: float, distance_m: float, include_shadowing: bool = True) -> float:
        """Compute received signal strength (dBm) at a given distance."""
        d = max(1.0, distance_m)
        path_loss_db = self.pl_d0_db + 10.0 * self.config.path_loss_exp * math.log10(d)
        shadowing = self.rng.gauss(0.0, self.config.shadowing_std_db) if include_shadowing else 0.0
        return tx_power_dbm - path_loss_db - shadowing

    def evaluate_transmission(
        self,
        sender: Vehicle,
        receiver: Vehicle,
        interferers: list[Vehicle],
    ) -> ChannelResult:
        """Evaluate whether a packet sent by `sender` is decoded by `receiver`."""
        distance_m = sender.pos.distance_to(receiver.pos)
        if distance_m > self.config.max_range_m:
            return ChannelResult(
                success=False,
                distance_m=distance_m,
                rx_power_dbm=-120.0,
                snr_db=-25.0,
                drop_reason="out_of_range",
            )

        rx_power_dbm = self.received_power_dbm(sender.tx_power_dbm, distance_m, include_shadowing=True)

        # Sum thermal noise + co-channel interference in linear mW domain
        noise_mw = 10.0 ** (self.config.noise_floor_dbm / 10.0)
        interference_mw = 0.0
        for interf in interferers:
            if interf.node_id == sender.node_id or interf.node_id == receiver.node_id:
                continue
            d_int_rx = interf.pos.distance_to(receiver.pos)
            if d_int_rx <= self.config.max_range_m * 1.5:
                d_int_tx = interf.pos.distance_to(sender.pos)
                # CSMA/CA: nodes within sensing range defer except for rare slot collisions
                is_hidden_terminal = d_int_tx > self.config.max_range_m * 0.85
                collision_factor = 0.35 if is_hidden_terminal else 0.02
                int_dbm = self.received_power_dbm(interf.tx_power_dbm, d_int_rx, include_shadowing=False)
                interference_mw += collision_factor * (10.0 ** (int_dbm / 10.0))

        total_noise_dbm = 10.0 * math.log10(noise_mw + interference_mw)
        snr_db = rx_power_dbm - total_noise_dbm

        if snr_db < self.config.snr_threshold_db:
            reason = "interference" if interference_mw > noise_mw else "snr_too_low"
            return ChannelResult(
                success=False,
                distance_m=distance_m,
                rx_power_dbm=rx_power_dbm,
                snr_db=snr_db,
                drop_reason=reason,
            )

        return ChannelResult(
            success=True,
            distance_m=distance_m,
            rx_power_dbm=rx_power_dbm,
            snr_db=snr_db,
            drop_reason=None,
        )

    def transmission_delay_s(self, payload_bytes: int, distance_m: float) -> float:
        """Serialization + propagation + MAC contention backoff delay in seconds."""
        serialization_s = (payload_bytes * 8.0) / (self.config.bitrate_mbps * 1e6)
        propagation_s = distance_m / 3e8
        mac_backoff_s = self.rng.uniform(0.0005, 0.0025)
        return serialization_s + propagation_s + mac_backoff_s
