import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rtos import BinarySemaphore, Queue, QueueSet, RTOSKernel


def test_periodic_isr_wakeups():
    kernel = RTOSKernel(proc_clock_mhz=7.3728, ctx_switch_cycles=0)
    sem = BinarySemaphore(name="xCamFrameSem")
    wakeup_times = []

    def isr_cam(k):
        sem.give_from_isr(k)

    def task_capture(k):
        while True:
            yield sem.take()
            wakeup_times.append(round(k.now_us, 3))

    kernel.create_task("vTaskCapture", priority=4, func=task_capture)
    kernel.register_periodic_isr(period_us=10_000.0, callback=isr_cam, start_us=0.0)
    kernel.run(until_us=35_000.0)

    assert wakeup_times == [0.0, 10_000.0, 20_000.0, 30_000.0]


def test_mid_execution_preemption():
    kernel = RTOSKernel(proc_clock_mhz=1.0, ctx_switch_cycles=10)
    sem = BinarySemaphore(name="xHighSem")
    events = []

    def low_task(k):
        events.append(("low_start", round(k.now_us, 1)))
        yield k.consume_cycles(500)
        events.append(("low_end", round(k.now_us, 1)))

    def high_task(k):
        yield sem.take()
        events.append(("high_start", round(k.now_us, 1)))
        yield k.consume_cycles(100)
        events.append(("high_end", round(k.now_us, 1)))

    t_low = kernel.create_task("vTaskEncode", priority=2, func=low_task)
    kernel.create_task("vTaskCapture", priority=4, func=high_task)
    kernel.schedule_isr(delay_us=200.0, callback=lambda k: sem.give_from_isr(k))

    kernel.run(until_us=1000.0)

    assert t_low.preemptions == 1
    assert [e[0] for e in events] == ["low_start", "high_start", "high_end", "low_end"]
    assert round(t_low.total_active_cycles, 1) == 500.0


def test_queue_drops_and_queueset_priority():
    kernel = RTOSKernel(proc_clock_mhz=1.0, ctx_switch_cycles=0)
    q_high = Queue(max_len=2, drop_policy="drop_newest", name="C1_High")
    q_low = Queue(max_len=2, drop_policy="drop_newest", name="C2_Low")
    q_set = QueueSet([q_high, q_low])
    received = []

    def producer(k):
        assert (yield q_low.send("L1", timeout_us=0)) is True
        assert (yield q_low.send("L2", timeout_us=0)) is True
        assert (yield q_low.send("L3_drop", timeout_us=0)) is False
        assert (yield q_high.send("H1", timeout_us=0)) is True

    def consumer(k):
        yield k.delay_us(50.0)
        for _ in range(3):
            chosen_q = yield q_set.select()
            item = yield chosen_q.receive(timeout_us=0)
            received.append(item)

    kernel.create_task("Producer", priority=3, func=producer)
    kernel.create_task("Consumer", priority=2, func=consumer)
    kernel.run(until_us=200.0)

    assert q_low.drops == 1
    assert received == ["H1", "L1", "L2"]


def test_tickless_deep_sleep_accounting():
    kernel = RTOSKernel(proc_clock_mhz=1.0, ctx_switch_cycles=0, sleep_min_us=2000.0)

    def periodic_task(k):
        while True:
            yield k.consume_cycles(500)
            yield k.delay_us(9500.0)

    kernel.create_task("Sensor", priority=3, func=periodic_task)
    kernel.run(until_us=20_000.0)

    assert round(kernel.active_us, 1) == 1000.0
    assert round(kernel.deep_sleep_us, 1) == 19_000.0
    assert round(kernel.idle_us, 1) == 0.0
