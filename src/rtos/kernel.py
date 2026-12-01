import heapq
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Generator, List, Optional, Tuple

from .primitives import (
    BinarySemaphore,
    CountingSemaphore,
    EventGroup,
    Queue,
    QueueSet,
    _WaitRequest,
)


class TaskState(Enum):
    READY = "READY"
    RUNNING = "RUNNING"
    BLOCKED = "BLOCKED"
    FINISHED = "FINISHED"


class CPUState(Enum):
    ACTIVE = "ACTIVE"
    IDLE = "IDLE"
    DEEP_SLEEP = "DEEP_SLEEP"


@dataclass
class _ConsumeCycles:
    cycles: float


@dataclass
class _DelayUs:
    us: float


@dataclass
class TCB:
    name: str
    priority: int
    generator: Generator
    state: TaskState = TaskState.READY
    remaining_cycles: float = 0.0
    pending_result: Any = None
    has_started: bool = False
    blocked_on: Any = None
    total_active_cycles: float = 0.0
    preemptions: int = 0
    context_switches: int = 0


class RTOSKernel:
    """Deterministic virtual-time discrete-event FreeRTOS kernel."""

    def __init__(
        self,
        proc_clock_mhz: float = 7.3728,
        tick_rate_hz: int = 1000,
        ctx_switch_cycles: int = 120,
        sleep_min_us: float = 2000.0,
    ):
        self.proc_clock_mhz = proc_clock_mhz
        self.tick_rate_hz = tick_rate_hz
        self.ctx_switch_cycles = ctx_switch_cycles
        self.sleep_min_us = sleep_min_us

        self.now_us: float = 0.0
        self.tasks: List[TCB] = []
        self.current_task: Optional[TCB] = None
        self.cpu_state: CPUState = CPUState.IDLE

        self._events: List[Tuple[float, int, str, Any]] = []
        self._seq: int = 0

        self.active_us: float = 0.0
        self.idle_us: float = 0.0
        self.deep_sleep_us: float = 0.0
        self.ctx_switch_count: int = 0
        self.ctx_switch_total_cycles: float = 0.0

    def cycles_to_us(self, cycles: float) -> float:
        return cycles / self.proc_clock_mhz

    def us_to_cycles(self, us: float) -> float:
        return us * self.proc_clock_mhz

    def consume_cycles(self, cycles: float) -> _ConsumeCycles:
        return _ConsumeCycles(float(cycles))

    def delay_us(self, us: float) -> _DelayUs:
        return _DelayUs(float(us))

    def create_task(self, name: str, priority: int, func: Callable[..., Generator]) -> TCB:
        tcb = TCB(name=name, priority=priority, generator=func(self))
        self.tasks.append(tcb)
        return tcb

    def schedule_isr(self, delay_us: float, callback: Callable[["RTOSKernel"], None]):
        self._push_event(self.now_us + delay_us, "ISR", callback)

    def register_periodic_isr(
        self,
        period_us: float,
        callback: Callable[["RTOSKernel"], None],
        start_us: float = 0.0,
    ):
        def _periodic_wrapper(kernel: "RTOSKernel"):
            callback(kernel)
            kernel._push_event(kernel.now_us + period_us, "ISR", _periodic_wrapper)

        self._push_event(start_us, "ISR", _periodic_wrapper)

    def _push_event(self, time_us: float, kind: str, payload: Any):
        self._seq += 1
        heapq.heappush(self._events, (time_us, self._seq, kind, payload))

    def _unblock_task(self, tcb: TCB, result: Any):
        if tcb.state == TaskState.BLOCKED:
            tcb.state = TaskState.READY
            tcb.blocked_on = None
            tcb.pending_result = result

    def _pick_next_task(self) -> Optional[TCB]:
        ready = [t for t in self.tasks if t.state in (TaskState.READY, TaskState.RUNNING)]
        if not ready:
            return None
        return max(ready, key=lambda t: t.priority)

    def _process_due_events(self):
        while self._events and self._events[0][0] <= self.now_us + 1e-9:
            _, _, kind, payload = heapq.heappop(self._events)
            if kind == "ISR":
                payload(self)
            elif kind == "WAKE":
                tcb, expected_prim = payload
                if tcb.state == TaskState.BLOCKED and tcb.blocked_on is expected_prim:
                    if expected_prim is not None:
                        expected_prim._remove_waiter(tcb)
                    self._unblock_task(tcb, False if expected_prim is not None else None)

    def _handle_wait(self, tcb: TCB, req: _WaitRequest) -> bool:
        prim = req.primitive

        if isinstance(prim, Queue):
            if req.op == "send":
                ok = prim._try_send(self, req.arg)
                if ok or req.timeout_us == 0:
                    tcb.pending_result = ok
                    return True
            elif req.op == "receive":
                ok, item = prim._try_receive(self)
                if ok:
                    tcb.pending_result = item
                    return True
                if req.timeout_us == 0:
                    tcb.pending_result = None
                    return True
        elif isinstance(prim, QueueSet):
            chosen = prim._try_select()
            if chosen is not None:
                tcb.pending_result = chosen
                return True
            if req.timeout_us == 0:
                tcb.pending_result = None
                return True
        elif isinstance(prim, (BinarySemaphore, CountingSemaphore)):
            if prim._try_take():
                tcb.pending_result = True
                return True
            if req.timeout_us == 0:
                tcb.pending_result = False
                return True
        elif isinstance(prim, EventGroup):
            mask, wait_all, clear_on_exit = req.arg
            ok, bits = prim._try_wait(mask, wait_all, clear_on_exit)
            if ok:
                tcb.pending_result = bits
                return True
            if req.timeout_us == 0:
                tcb.pending_result = 0
                return True

        tcb.state = TaskState.BLOCKED
        tcb.blocked_on = prim
        prim._add_waiter(tcb, req.op, req.arg)
        if req.timeout_us is not None:
            self._push_event(self.now_us + req.timeout_us, "WAKE", (tcb, prim))
        return False

    def run(self, until_us: float):
        while self.now_us < until_us - 1e-9:
            self._process_due_events()

            next_task = self._pick_next_task()

            if next_task is None:
                self.current_task = None
                next_t = min(self._events[0][0], until_us) if self._events else until_us
                dt = max(0.0, next_t - self.now_us)
                if dt >= self.sleep_min_us:
                    self.cpu_state = CPUState.DEEP_SLEEP
                    self.deep_sleep_us += dt
                else:
                    self.cpu_state = CPUState.IDLE
                    self.idle_us += dt
                self.now_us = next_t
                continue

            if self.current_task is not next_task:
                if self.current_task is not None and self.current_task.state == TaskState.RUNNING:
                    self.current_task.state = TaskState.READY
                    if self.current_task.remaining_cycles > 0:
                        self.current_task.preemptions += 1

                self.current_task = next_task
                self.current_task.state = TaskState.RUNNING
                self.current_task.context_switches += 1
                self.ctx_switch_count += 1
                self.ctx_switch_total_cycles += self.ctx_switch_cycles

                ctx_us = self.cycles_to_us(self.ctx_switch_cycles)
                step_us = min(ctx_us, until_us - self.now_us)
                self.active_us += step_us
                self.now_us += step_us
                self.cpu_state = CPUState.ACTIVE
                continue

            task = self.current_task
            if task.remaining_cycles <= 1e-9:
                try:
                    if not task.has_started:
                        task.has_started = True
                        cmd = next(task.generator)
                    else:
                        res = task.pending_result
                        task.pending_result = None
                        cmd = task.generator.send(res)
                except StopIteration:
                    task.state = TaskState.FINISHED
                    self.current_task = None
                    continue

                if isinstance(cmd, _ConsumeCycles):
                    task.remaining_cycles = cmd.cycles
                elif isinstance(cmd, _DelayUs):
                    task.state = TaskState.BLOCKED
                    task.blocked_on = None
                    self._push_event(self.now_us + cmd.us, "WAKE", (task, None))
                    self.current_task = None
                    continue
                elif isinstance(cmd, _WaitRequest):
                    if not self._handle_wait(task, cmd):
                        self.current_task = None
                    continue

            exec_us = self.cycles_to_us(task.remaining_cycles)
            next_event_t = min(self._events[0][0], until_us) if self._events else until_us
            avail_us = max(0.0, next_event_t - self.now_us)
            self.cpu_state = CPUState.ACTIVE

            if exec_us <= avail_us + 1e-9:
                self.now_us += exec_us
                self.active_us += exec_us
                task.total_active_cycles += task.remaining_cycles
                task.remaining_cycles = 0.0
            else:
                burned = self.us_to_cycles(avail_us)
                task.remaining_cycles -= burned
                task.total_active_cycles += burned
                self.active_us += avail_us
                self.now_us = next_event_t
