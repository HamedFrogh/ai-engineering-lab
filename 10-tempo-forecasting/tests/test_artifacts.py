from tempo import report


def test_committed_report_passes_every_gate():
    failed = [name for name, ok in report.check(report.load()) if not ok]
    assert not failed, failed
