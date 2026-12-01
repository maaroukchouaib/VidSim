import os
from typing import Dict, List


class RTOSTraceLogger:
    """Writes RTOS task, queue, and multi-state power traces as TSV files."""

    def __init__(self, trace_dir: str):
        self.trace_dir = trace_dir
        os.makedirs(self.trace_dir, exist_ok=True)
        self.task_rows: List[Dict] = []
        self.queue_rows: List[Dict] = []
        self.tx_events: List[Dict] = []

    def log_tx_packet(
        self,
        frame_nb: int,
        priority_class: str,
        size_bytes: int,
        enqueue_us: float,
        tx_done_us: float,
    ):
        self.tx_events.append(
            {
                "frame_nb": frame_nb,
                "priority_class": priority_class,
                "size_bytes": size_bytes,
                "enqueue_us": round(enqueue_us, 2),
                "tx_done_us": round(tx_done_us, 2),
                "latency_us": round(tx_done_us - enqueue_us, 2),
            }
        )

    def write_all(self, kernel, queues: List, energy_breakdown, dropped_frames: int, deadline_misses: int):
        # 1. rtos-tasks.tsv
        tasks_path = os.path.join(self.trace_dir, "rtos-tasks.tsv")
        with open(tasks_path, "w", encoding="utf-8") as f:
            f.write("task_name\tpriority\tactive_cycles\tactive_ms\tpreemptions\tcontext_switches\n")
            for t in kernel.tasks:
                active_ms = kernel.cycles_to_us(t.total_active_cycles) / 1000.0
                f.write(
                    f"{t.name}\t{t.priority}\t{t.total_active_cycles:.1f}\t"
                    f"{active_ms:.3f}\t{t.preemptions}\t{t.context_switches}\n"
                )

        # 2. rtos-queues.tsv
        queues_path = os.path.join(self.trace_dir, "rtos-queues.tsv")
        with open(queues_path, "w", encoding="utf-8") as f:
            f.write("queue_name\tmax_len\tmax_depth\tdrops\tremaining\n")
            for q in queues:
                f.write(f"{q.name}\t{q.max_len}\t{q.max_depth}\t{q.drops}\t{q.depth}\n")

        # 3. rtos-power.tsv
        power_path = os.path.join(self.trace_dir, "rtos-power.tsv")
        with open(power_path, "w", encoding="utf-8") as f:
            f.write("metric\tvalue\tunit\n")
            f.write(f"sim_time\t{kernel.now_us / 1000.0:.3f}\tms\n")
            f.write(f"cpu_active_time\t{kernel.active_us / 1000.0:.3f}\tms\n")
            f.write(f"cpu_idle_time\t{kernel.idle_us / 1000.0:.3f}\tms\n")
            f.write(f"cpu_deep_sleep_time\t{kernel.deep_sleep_us / 1000.0:.3f}\tms\n")
            f.write(f"ctx_switches\t{kernel.ctx_switch_count}\tcount\n")
            f.write(f"dropped_frames\t{dropped_frames}\tframes\n")
            f.write(f"deadline_misses\t{deadline_misses}\tframes\n")
            f.write(f"cpu_active_energy\t{energy_breakdown.cpu_active_mj:.6f}\tmJ\n")
            f.write(f"cpu_idle_energy\t{energy_breakdown.cpu_idle_mj:.6f}\tmJ\n")
            f.write(f"cpu_sleep_energy\t{energy_breakdown.cpu_sleep_mj:.6f}\tmJ\n")
            f.write(f"capture_energy\t{energy_breakdown.capture_mj:.6f}\tmJ\n")
            f.write(f"radio_tx_energy\t{energy_breakdown.radio_tx_mj:.6f}\tmJ\n")
            f.write(f"radio_cca_energy\t{energy_breakdown.radio_cca_mj:.6f}\tmJ\n")
            f.write(f"wasted_energy\t{energy_breakdown.wasted_mj:.6f}\tmJ\n")
            f.write(f"total_energy\t{energy_breakdown.total_mj:.6f}\tmJ\n")

        # 4. rtos-tx.tsv
        tx_path = os.path.join(self.trace_dir, "rtos-tx.tsv")
        with open(tx_path, "w", encoding="utf-8") as f:
            f.write("frame_nb\tpriority_class\tsize_bytes\tenqueue_us\ttx_done_us\tlatency_us\n")
            for ev in self.tx_events:
                f.write(
                    f"{ev['frame_nb']}\t{ev['priority_class']}\t{ev['size_bytes']}\t"
                    f"{ev['enqueue_us']}\t{ev['tx_done_us']}\t{ev['latency_us']}\n"
                )
