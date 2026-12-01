import math
import cv2
import numpy as np

import core.capture as cap
import core.main_frame as main_frame
import core.roi as roi
import core.trace as trace

from .cycle_model import CycleModel
from .energy_model import EnergyModel
from .kernel import RTOSKernel
from .primitives import BinarySemaphore, Queue, QueueSet
from .trace_logger import RTOSTraceLogger


class SurveillanceNode:
    """Wires VidSim's ROI pipeline into a preemptive FreeRTOS task graph."""

    def __init__(self, para, frame_nb: int):
        self.para = para
        self.frame_nb = frame_nb
        self.seq_nb = [0]

        self.kernel = RTOSKernel(
            proc_clock_mhz=para.PROC_CLOCK,
            ctx_switch_cycles=getattr(para, "RTOS_CTX_SWITCH_CYCLES", 120),
            sleep_min_us=getattr(para, "RTOS_SLEEP_MIN_US", 2000.0),
        )
        self.cycles = CycleModel(para)
        self.energy = EnergyModel(para)
        self.logger = RTOSTraceLogger(para.trace_file_path)

        # FreeRTOS Primitives
        self.sem_cam = BinarySemaphore(name="xCamFrameSem")
        self.sem_tx_done = BinarySemaphore(name="xRadioTxDoneSem")
        self.q_raw = Queue(max_len=2, drop_policy="drop_newest", name="xRawFrameQueue")
        self.q_roi = Queue(max_len=2, drop_policy="drop_newest", name="xROIJobQueue")
        self.q_tx_high = Queue(max_len=16, drop_policy="drop_newest", name="xTxQueueHigh_C1")
        self.q_tx_low = Queue(max_len=16, drop_policy="drop_newest", name="xTxQueueLow_C2")
        self.q_tx_set = QueueSet([self.q_tx_high, self.q_tx_low], name="xTxQueueSet")

        self.frame_period_us = 1_000_000.0 / max(para.fps, 0.1)
        self.frame_deadline_us = getattr(para, "RTOS_FRAME_DEADLINE_US", None) or self.frame_period_us
        self.radio_bitrate_bps = getattr(para, "RADIO_BITRATE_BPS", 250_000.0)

        self._next_capture_idx = 1
        self.dropped_frames = 0
        self.deadline_misses = 0

    def _isr_camera_dma(self, k: RTOSKernel):
        if self._next_capture_idx <= self.frame_nb:
            self.sem_cam.give_from_isr(k)

    def _task_capture(self, k: RTOSKernel):
        num_blocks = (self.para.default_width // 8) * (self.para.default_height // 8)
        setup_cycles = self.cycles.capture_setup_cycles(num_blocks)

        while self._next_capture_idx <= self.frame_nb:
            yield self.sem_cam.take()
            idx = self._next_capture_idx
            self._next_capture_idx += 1

            frame = cap.get_captured_frame(idx)
            self.energy.record_capture(num_blocks)
            yield k.consume_cycles(setup_cycles)

            ok = yield self.q_raw.send((idx, frame, k.now_us), timeout_us=0)
            if not ok:
                self.dropped_frames += 1
                self.energy.record_wasted_cycles(setup_cycles, self.para.PROC_CLOCK)

    def _task_roi_detect(self, k: RTOSKernel):
        prev = None
        detect_cycles = self.cycles.roi_detect_cycles(
            self.para.default_width, self.para.default_height
        )

        while True:
            idx, frame, capture_us = yield self.q_raw.receive()
            if prev is None:
                prev = frame
                continue

            sad_map, r_mask, g_mask = roi.get_masks(frame, prev)
            c1, c2, c3 = roi.get_compression_masks(sad_map, r_mask, g_mask)

            cv2.imwrite(f"{self.para.masks_dir}/sadmap_frame{idx}.png", sad_map)
            cv2.imwrite(f"{self.para.masks_dir}/rmask_frame{idx}.png", r_mask)
            cv2.imwrite(f"{self.para.masks_dir}/gmask_frame{idx}.png", g_mask)
            cv2.imwrite(f"{self.para.masks_dir}/c1_frame{idx}.png", c1)
            cv2.imwrite(f"{self.para.masks_dir}/c2_frame{idx}.png", c2)
            cv2.imwrite(f"{self.para.masks_dir}/c3_frame{idx}.png", c3)

            roi_frame = roi.apply_mask(frame, g_mask)
            cv2.imwrite(f"{self.para.roi_frame_dir}/roi_frame{idx}.png", roi_frame)
            prev = frame

            yield k.consume_cycles(detect_cycles)
            ok = yield self.q_roi.send((idx, roi_frame, c1, c2, c3, capture_us), timeout_us=0)
            if not ok:
                self.dropped_frames += 1
                self.energy.record_wasted_cycles(detect_cycles, self.para.PROC_CLOCK)

    def _task_roi_encode(self, k: RTOSKernel):
        block_cycles_c1 = self.cycles.encode_block_cycles(nonzero_coeffs=24)
        block_cycles_c2 = self.cycles.encode_block_cycles(nonzero_coeffs=12)

        while True:
            idx, roi_frame, c1, c2, c3, capture_us = yield self.q_roi.receive()

            # Count active 8x8 blocks in C1 (high priority) and C2 (low priority)
            h, w = roi_frame.shape[:2]
            c1_blocks, c2_blocks = 0, 0
            for y in range(0, h, 8):
                for x in range(0, w, 8):
                    if np.any(c1[y : y + 8, x : x + 8]):
                        c1_blocks += 1
                    elif np.any(c2[y : y + 8, x : x + 8]):
                        c2_blocks += 1

            # Yield per 8x8 block so higher-priority tasks can preempt mid-frame
            spent_cycles = 0.0
            for _ in range(c1_blocks):
                yield k.consume_cycles(block_cycles_c1)
                spent_cycles += block_cycles_c1
            for _ in range(c2_blocks):
                yield k.consume_cycles(block_cycles_c2)
                spent_cycles += block_cycles_c2

            # Deadline check
            if (k.now_us - capture_us) > self.frame_deadline_us:
                self.deadline_misses += 1
                self.energy.record_wasted_cycles(spent_cycles, self.para.PROC_CLOCK)

            # Run VidSim's actual ROI encoder to generate standard trace & reference frames
            frame_record = trace.frame_record()
            frame_record.frameNb = idx
            frame_record.frameType = "M"
            frame_record.layersSizeVector = [0] * self.para.level_numbers
            main_frame.encode_roi_main_frame(
                roi_frame, frame_record, idx, self.seq_nb, c1, c2, c3
            )

            # Packetize encoded bytes into C1 (High) and C2 (Low) TX queues
            total_bytes = max(sum(frame_record.layersSizeVector), 64)
            total_active = max(c1_blocks + c2_blocks, 1)
            c1_bytes = int(total_bytes * (c1_blocks / total_active))
            c2_bytes = total_bytes - c1_bytes
            mtu = max(int(self.para.packed_load_size), 64)

            for prio_label, q_target, n_bytes in (
                ("C1", self.q_tx_high, c1_bytes),
                ("C2", self.q_tx_low, c2_bytes),
            ):
                if n_bytes <= 0:
                    continue
                n_pkts = math.ceil(n_bytes / mtu)
                for p in range(n_pkts):
                    pkt_size = min(mtu, n_bytes - p * mtu)
                    yield q_target.send((idx, prio_label, pkt_size, k.now_us), timeout_us=0)

    def _task_radio_tx(self, k: RTOSKernel):
        while True:
            chosen_q = yield self.q_tx_set.select()
            pkt = yield chosen_q.receive(timeout_us=0)
            if pkt is None:
                continue

            frame_nb, prio_label, pkt_size, enqueue_us = pkt
            cca_us = 192.0
            total_air_us = self.cycles.radio_tx_airtime_us(
                pkt_size, bitrate_bps=self.radio_bitrate_bps, cca_us=cca_us
            )
            payload_air_us = max(0.0, total_air_us - cca_us)

            # Schedule radio TX-complete ISR and wait
            k.schedule_isr(total_air_us, lambda kk: self.sem_tx_done.give_from_isr(kk))
            yield self.sem_tx_done.take()

            self.energy.record_radio_tx(payload_air_us, cca_us=cca_us)
            self.logger.log_tx_packet(frame_nb, prio_label, pkt_size, enqueue_us, k.now_us)

    def run(self):
        self.kernel.create_task("vTaskCapture", priority=4, func=self._task_capture)
        self.kernel.create_task("vTaskROIDetect", priority=3, func=self._task_roi_detect)
        self.kernel.create_task("vTaskRadioTX", priority=3, func=self._task_radio_tx)
        self.kernel.create_task("vTaskROIEncode", priority=2, func=self._task_roi_encode)

        self.kernel.register_periodic_isr(
            period_us=self.frame_period_us,
            callback=self._isr_camera_dma,
            start_us=0.0,
        )

        # Run long enough to capture + drain the final frame's encoding & radio TX
        sim_duration_us = (self.frame_nb + 2) * self.frame_period_us
        self.kernel.run(until_us=sim_duration_us)

        breakdown = self.energy.finalize_cpu_energy(self.kernel)
        self.logger.write_all(
            self.kernel,
            [self.q_raw, self.q_roi, self.q_tx_high, self.q_tx_low],
            breakdown,
            self.dropped_frames,
            self.deadline_misses,
        )
        return breakdown
