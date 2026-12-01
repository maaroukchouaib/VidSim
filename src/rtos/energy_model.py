from dataclasses import dataclass


@dataclass
class EnergyBreakdown:
    cpu_active_mj: float = 0.0
    cpu_idle_mj: float = 0.0
    cpu_sleep_mj: float = 0.0
    capture_mj: float = 0.0
    radio_tx_mj: float = 0.0
    radio_cca_mj: float = 0.0
    wasted_mj: float = 0.0

    @property
    def total_mj(self) -> float:
        return (
            self.cpu_active_mj
            + self.cpu_idle_mj
            + self.cpu_sleep_mj
            + self.capture_mj
            + self.radio_tx_mj
            + self.radio_cca_mj
        )


class EnergyModel:
    """Multi-state MCU, camera, and radio energy accounting (all outputs in mJ)."""

    def __init__(
        self,
        para=None,
        p_active_w: float = None,
        p_idle_w: float = 0.008,
        p_sleep_w: float = 0.00005,
        p_radio_tx_w: float = 0.052,
        p_radio_cca_w: float = 0.059,
    ):
        self.para = para
        default_active = getattr(para, "POWER", 0.023) if para is not None else 0.023
        self.p_active_w = p_active_w if p_active_w is not None else default_active
        self.p_idle_w = p_idle_w
        self.p_sleep_w = p_sleep_w
        self.p_radio_tx_w = p_radio_tx_w
        self.p_radio_cca_w = p_radio_cca_w
        self.capture_e_per_block_j = (
            getattr(para, "CAPTURE_E_PER_BLOCK", 2.65e-6) if para is not None else 2.65e-6
        )

        self.breakdown = EnergyBreakdown()

    def _us_to_mj(self, duration_us: float, power_w: float) -> float:
        # Watts * microseconds * 1e-6 = Joules; * 1e3 = mJ -> * 1e-3
        return duration_us * power_w * 1e-3

    def record_capture(self, num_blocks: int) -> float:
        mj = num_blocks * self.capture_e_per_block_j * 1e3
        self.breakdown.capture_mj += mj
        return mj

    def record_radio_tx(self, payload_airtime_us: float, cca_us: float = 192.0) -> float:
        tx_mj = self._us_to_mj(payload_airtime_us, self.p_radio_tx_w)
        cca_mj = self._us_to_mj(cca_us, self.p_radio_cca_w)
        self.breakdown.radio_tx_mj += tx_mj
        self.breakdown.radio_cca_mj += cca_mj
        return tx_mj + cca_mj

    def record_wasted_cycles(self, cycles: float, proc_clock_mhz: float) -> float:
        """Track energy spent encoding/processing frames or packets later dropped."""
        us = cycles / proc_clock_mhz
        mj = self._us_to_mj(us, self.p_active_w)
        self.breakdown.wasted_mj += mj
        return mj

    def finalize_cpu_energy(self, kernel) -> EnergyBreakdown:
        """Populate CPU Active, Idle, and Deep Sleep energy from RTOSKernel telemetry."""
        self.breakdown.cpu_active_mj = self._us_to_mj(kernel.active_us, self.p_active_w)
        self.breakdown.cpu_idle_mj = self._us_to_mj(kernel.idle_us, self.p_idle_w)
        self.breakdown.cpu_sleep_mj = self._us_to_mj(kernel.deep_sleep_us, self.p_sleep_w)
        return self.breakdown
