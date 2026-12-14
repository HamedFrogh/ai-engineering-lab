from ledger import report


def test_committed_report_passes_every_gate():
    r = report.load()
    failed = [k for k, ok in report.gates(r).items() if not ok]
    assert not failed, failed
