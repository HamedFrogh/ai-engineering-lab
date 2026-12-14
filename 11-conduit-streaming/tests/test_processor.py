from conftest import event

from conduit.log import Log
from conduit.processor import Config, Processor
from conduit.sink import Sink


def run(log, tmp_path, records, end=False, **cfg):
    sink = Sink(tmp_path / "r.db")
    proc = Processor(log, sink, Config(**{"checkpoint_every": 1, **cfg}))
    log.append(0, [{"arrival": 0, "value": r} for r in records])
    proc.run(end_of_input=end)
    return proc, sink


def tumbling(sink):
    return {w["start"]: w for w in sink.windows("tumbling_1m")}


def test_out_of_order_within_the_bound_is_counted(one_partition, tmp_path):
    recs = [event(1, 10_000), event(2, 62_000), event(3, 58_000), event(4, 200_000)]
    _, sink = run(one_partition, tmp_path, recs)
    w = tumbling(sink)
    assert w[0]["events"] == 2 and w[60_000]["events"] == 1


def test_exactly_once_results_wait_for_the_checkpoint(one_partition, tmp_path):
    proc, sink = run(one_partition, tmp_path, [event(1, 10_000), event(2, 200_000)], checkpoint_every=5)
    assert proc.wm == 195_000 and tumbling(sink) == {}  # fired, but staged until the next commit
    proc.run(end_of_input=True)
    assert tumbling(sink)[0]["events"] == 1


def test_window_does_not_fire_before_the_watermark(one_partition, tmp_path):
    proc, sink = run(one_partition, tmp_path, [event(1, 10_000), event(2, 63_000)])
    assert proc.wm == 58_000 and tumbling(sink) == {}


def test_late_but_allowed_updates_and_too_late_goes_to_late_table(one_partition, tmp_path):
    recs = [event(1, 10_000), event(2, 100_000), event(3, 20_000), event(4, 300_000), event(5, 30_000)]
    _, sink = run(one_partition, tmp_path, recs, batch_size=1)
    w = tumbling(sink)[0]
    assert w["events"] == 2 and w["version"] == 2  # event 3 arrived late but within 120 s
    late = sink.db.execute("SELECT event_id FROM late WHERE op = 'tumbling_1m'").fetchall()
    assert late == [("x5",)]  # watermark 295 s passed 60 s + 120 s lateness


def test_duplicates_and_dead_letters(one_partition, tmp_path):
    bad = event(9, 5) | {"kind": "refund"}
    proc, sink = run(one_partition, tmp_path, [event(1, 5), event(1, 5), bad], end=True)
    assert proc.counters["duplicates"] == 1 and proc.counters["dead_letters"] == 1
    assert "unknown value" in sink.db.execute("SELECT reason FROM dead_letters").fetchone()[0]
    assert tumbling(sink)[0]["events"] == 1


def test_silent_partition_holds_the_watermark(tmp_path):
    log = Log(tmp_path / "log", partitions=2)
    log.append(1, [{"arrival": 0, "value": event(1, 1_000)}])
    sink = Sink(tmp_path / "r.db")
    proc = Processor(log, sink, Config(batch_size=1))
    log.append(0, [{"arrival": 0, "value": event(2, 500_000)}])
    proc.step()  # reads partition 0 first: partition 1 is unread, so no watermark yet
    assert proc.wm is None
    proc.run(end_of_input=False)
    assert proc.wm == 1_000 - 5_000


def test_idle_partition_releases_the_watermark(tmp_path):
    now = [0.0]
    log = Log(tmp_path / "log", partitions=2)
    log.append(0, [{"arrival": 0, "value": event(1, 1_000)}])
    log.append(1, [{"arrival": 0, "value": event(2, 400_000)}])
    proc = Processor(log, Sink(tmp_path / "r.db"), Config(idle_timeout_s=10), clock=lambda: now[0])
    proc.run(end_of_input=False)
    assert proc.wm == -4_000
    now[0] = 11.0
    log.append(1, [{"arrival": 0, "value": event(3, 400_100)}])
    proc.run(end_of_input=False)
    assert proc.wm == 395_100  # partition 0 went quiet for 11 s and stopped holding everyone back


def test_end_of_input_fires_everything_and_frees_state(one_partition, tmp_path):
    proc, sink = run(one_partition, tmp_path, [event(1, 10_000, kind="purchase", amount=250)], end=True)
    assert tumbling(sink)[0]["revenue_cents"] == 250
    assert proc.windows == {} and proc.seen == {}
