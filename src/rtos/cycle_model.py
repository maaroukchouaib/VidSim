from typing import Optional


# Lookup tables matching src/core/main_frame.py
_LLM_ADD = [0, 7, 13, 19, 23, 25, 27, 29, 29]
_ACC_LLM_ADD = [0, 7, 20, 39, 62, 87, 114, 143, 172]
_LLM_MUL = [0, 0, 5, 7, 8, 9, 10, 11, 11]
_ACC_LLM_MUL = [0, 0, 5, 12, 20, 29, 39, 50, 61]

_BIN_ADD = [0, 7, 13, 19, 27, 28, 28, 28, 30]
_ACC_BIN_ADD = [0, 7, 20, 39, 66, 94, 122, 150, 180]
_BIN_SHIFT = [0, 0, 2, 6, 11, 12, 12, 12, 13]
_ACC_BIN_SHIFT = [0, 0, 2, 8, 19, 31, 43, 55, 68]


class CycleModel:
    """Estimates MCU CPU cycles and radio airtime for VidSim surveillance tasks."""

    def __init__(self, para=None):
        self.para = para

    def _get(self, attr: str, default):
        return getattr(self.para, attr, default) if self.para is not None else default

    def capture_setup_cycles(self, num_blocks: int) -> float:
        """DMA buffer setup and per-block copy/handover overhead."""
        return 250.0 + num_blocks * 12.0

    def roi_detect_cycles(self, width: int, height: int) -> float:
        """Cycles for abs_diff + block mean mapping + compression mask generation."""
        pixels = width * height
        blocks = (width // 8) * (height // 8)
        c_add = self._get("CYCLES_PER_ADD", 1)
        c_shift = self._get("CYCLES_PER_SHIFT", 1)
        # Per-pixel abs_diff (~3 ops) + block accumulation & threshold (~16 ops/block)
        return pixels * (3 * c_add) + blocks * (16 * c_add + 2 * c_shift)

    def dct_block_cycles(self) -> float:
        """Cycles for a single 8x8 DCT block, matching VidSim's DCT configuration."""
        dct = self._get("DCT", "CLA")
        z = int(self._get("zone_size", 8))
        c_add = self._get("CYCLES_PER_ADD", 1)
        c_fadd = self._get("CYCLES_PER_FADD", 20)
        c_shift = self._get("CYCLES_PER_SHIFT", 1)
        c_fmul = self._get("CYCLES_PER_FMUL", 100)

        if dct == "CLA":
            return (
                self._get("CLA_ADD_NB", 464) * c_fadd
                + self._get("CLA_MUL_NB", 192) * c_fmul
            )

        if dct.startswith("t"):
            add_llm = _LLM_ADD[z] * z + _ACC_LLM_ADD[z]
            mul_llm = _LLM_MUL[z] * z + _ACC_LLM_MUL[z]
            add_bin = _BIN_ADD[z] * z + _ACC_BIN_ADD[z]
            shift_bin = _BIN_SHIFT[z] * z + _ACC_BIN_SHIFT[z]
        else:  # 's' square zone
            add_llm = _LLM_ADD[z] * (z + 8)
            mul_llm = _LLM_MUL[z] * (z + 8)
            add_bin = _BIN_ADD[z] * (z + 8)
            shift_bin = _BIN_SHIFT[z] * (z + 8)

        if dct[1:] == "LLM":
            return c_fadd * add_llm + c_fmul * mul_llm
        return c_add * add_bin + c_shift * shift_bin

    def quant_block_cycles(self, nonzero_coeffs: int) -> float:
        """Cycles to quantize non-zero coefficients in a single 8x8 block."""
        dct = self._get("DCT", "CLA")
        if dct == "CLA" or dct[1:] == "LLM":
            return nonzero_coeffs * self._get("CYCLES_PER_FMUL", 100)
        return nonzero_coeffs * self._get("CYCLES_PER_MUL", 2)

    def entropy_block_cycles(self, nonzero_coeffs: int) -> float:
        """Cycles for zigzag scan + RLE/Exp-Golomb encoding of one 8x8 block."""
        c_add = self._get("CYCLES_PER_ADD", 1)
        c_shift = self._get("CYCLES_PER_SHIFT", 1)
        return 64 * c_add + nonzero_coeffs * (6 * c_add + 4 * c_shift)

    def encode_block_cycles(self, nonzero_coeffs: int = 16) -> float:
        """Total CPU cycles for DCT + quantization + entropy coding of one 8x8 block."""
        return (
            self.dct_block_cycles()
            + self.quant_block_cycles(nonzero_coeffs)
            + self.entropy_block_cycles(nonzero_coeffs)
        )

    def radio_tx_airtime_us(
        self,
        payload_bytes: int,
        bitrate_bps: Optional[float] = None,
        cca_us: float = 192.0,
        header_bytes: int = 16,
    ) -> float:
        """Radio CCA + PHY/MAC airtime in microseconds."""
        bps = bitrate_bps or self._get("RADIO_BITRATE_BPS", 250_000.0)
        total_bits = (payload_bytes + header_bytes) * 8.0
        return cca_us + (total_bits / bps) * 1e6
