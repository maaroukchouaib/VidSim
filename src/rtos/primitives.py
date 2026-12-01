from collections import deque
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class _WaitRequest:
    primitive: Any
    op: str
    arg: Any = None
    timeout_us: Optional[float] = None


class _BasePrimitive:
    def __init__(self, name: str = ""):
        self.name = name
        self._waiters: List[Any] = []

    def _add_waiter(self, tcb, op: str, arg: Any = None):
        self._waiters.append((tcb, op, arg))
        self._waiters.sort(key=lambda w: -w[0].priority)

    def _remove_waiter(self, tcb):
        self._waiters = [w for w in self._waiters if w[0] is not tcb]


class Queue(_BasePrimitive):
    def __init__(self, max_len: int, drop_policy: str = "drop_newest", name: str = ""):
        super().__init__(name)
        self.max_len = max_len
        self.drop_policy = drop_policy
        self._buf: deque = deque()
        self.max_depth: int = 0
        self.drops: int = 0
        self._queue_sets: List["QueueSet"] = []

    @property
    def depth(self) -> int:
        return len(self._buf)

    def is_empty(self) -> bool:
        return len(self._buf) == 0

    def is_full(self) -> bool:
        return len(self._buf) >= self.max_len

    def send(self, item: Any, timeout_us: Optional[float] = 0.0):
        return _WaitRequest(self, "send", item, timeout_us)

    def receive(self, timeout_us: Optional[float] = None):
        return _WaitRequest(self, "receive", None, timeout_us)

    def send_from_isr(self, kernel, item: Any) -> bool:
        return self._try_send(kernel, item)

    def _try_send(self, kernel, item: Any) -> bool:
        for idx, (tcb, op, _) in enumerate(self._waiters):
            if op == "receive":
                self._waiters.pop(idx)
                kernel._unblock_task(tcb, item)
                return True

        if self.is_full():
            if self.drop_policy == "overwrite_oldest" and self.max_len > 0:
                self._buf.popleft()
                self.drops += 1
            else:
                self.drops += 1
                return False

        self._buf.append(item)
        if len(self._buf) > self.max_depth:
            self.max_depth = len(self._buf)

        for qs in self._queue_sets:
            qs._notify_ready(kernel, self)
        return True

    def _try_receive(self, kernel) -> tuple[bool, Any]:
        if not self._buf:
            return False, None
        item = self._buf.popleft()
        for idx, (tcb, op, send_item) in enumerate(self._waiters):
            if op == "send":
                self._waiters.pop(idx)
                self._buf.append(send_item)
                if len(self._buf) > self.max_depth:
                    self.max_depth = len(self._buf)
                kernel._unblock_task(tcb, True)
                break
        return True, item


class QueueSet(_BasePrimitive):
    """Priority-ordered set of queues; select() returns the first non-empty queue."""

    def __init__(self, queues: List[Queue], name: str = ""):
        super().__init__(name)
        self.queues = list(queues)
        for q in self.queues:
            q._queue_sets.append(self)

    def select(self, timeout_us: Optional[float] = None):
        return _WaitRequest(self, "select", None, timeout_us)

    def _try_select(self) -> Optional[Queue]:
        for q in self.queues:
            if not q.is_empty():
                return q
        return None

    def _notify_ready(self, kernel, ready_queue: Queue):
        if self._waiters:
            tcb, _, _ = self._waiters.pop(0)
            chosen = self._try_select() or ready_queue
            kernel._unblock_task(tcb, chosen)


class BinarySemaphore(_BasePrimitive):
    def __init__(self, initial: int = 0, name: str = ""):
        super().__init__(name)
        self._count = 1 if initial > 0 else 0

    def take(self, timeout_us: Optional[float] = None):
        return _WaitRequest(self, "take", None, timeout_us)

    def give(self, kernel) -> bool:
        return self.give_from_isr(kernel)

    def give_from_isr(self, kernel) -> bool:
        if self._waiters:
            tcb, _, _ = self._waiters.pop(0)
            kernel._unblock_task(tcb, True)
            return True
        self._count = 1
        return True

    def _try_take(self) -> bool:
        if self._count > 0:
            self._count = 0
            return True
        return False


class CountingSemaphore(_BasePrimitive):
    def __init__(self, max_count: int, initial: int = 0, name: str = ""):
        super().__init__(name)
        self.max_count = max_count
        self._count = min(max_count, max(0, initial))

    @property
    def count(self) -> int:
        return self._count

    def take(self, timeout_us: Optional[float] = None):
        return _WaitRequest(self, "take", None, timeout_us)

    def give(self, kernel) -> bool:
        return self.give_from_isr(kernel)

    def give_from_isr(self, kernel) -> bool:
        if self._waiters:
            tcb, _, _ = self._waiters.pop(0)
            kernel._unblock_task(tcb, True)
            return True
        if self._count < self.max_count:
            self._count += 1
            return True
        return False

    def _try_take(self) -> bool:
        if self._count > 0:
            self._count -= 1
            return True
        return False


class EventGroup(_BasePrimitive):
    def __init__(self, name: str = ""):
        super().__init__(name)
        self.bits: int = 0

    def set_bits(self, kernel, bits: int):
        self.bits |= bits
        remaining = []
        for tcb, op, (mask, wait_all, clear_on_exit) in self._waiters:
            matched = ((self.bits & mask) == mask) if wait_all else bool(self.bits & mask)
            if matched:
                snapshot = self.bits
                if clear_on_exit:
                    self.bits &= ~mask
                kernel._unblock_task(tcb, snapshot)
            else:
                remaining.append((tcb, op, (mask, wait_all, clear_on_exit)))
        self._waiters = remaining

    def clear_bits(self, bits: int):
        self.bits &= ~bits

    def wait_bits(
        self,
        mask: int,
        wait_all: bool = False,
        clear_on_exit: bool = False,
        timeout_us: Optional[float] = None,
    ):
        return _WaitRequest(self, "wait_bits", (mask, wait_all, clear_on_exit), timeout_us)

    def _try_wait(self, mask: int, wait_all: bool, clear_on_exit: bool) -> tuple[bool, int]:
        matched = ((self.bits & mask) == mask) if wait_all else bool(self.bits & mask)
        if matched:
            snapshot = self.bits
            if clear_on_exit:
                self.bits &= ~mask
            return True, snapshot
        return False, 0
