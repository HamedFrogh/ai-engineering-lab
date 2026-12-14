from lift import report


def test_committed_report_passes_every_gate():
    r = report.load()
    failed = [k for k, ok in report.gates(r).items() if not ok]
    assert not failed, failed


def test_report_markdown_is_in_sync_with_json():
    assert (report.ARTIFACTS / "report.md").read_text() == report.markdown(report.load())
