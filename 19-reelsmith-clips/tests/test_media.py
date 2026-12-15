"""ffmpeg, framing and rendering."""

from __future__ import annotations

import json

import pytest
from conftest import needs_ffmpeg

from reelsmith import media, reframe
from reelsmith.captions import ass, chunks
from reelsmith.media import RenderSpec, VideoInfo
from reelsmith.transcript import Word


def vi(w, h, audio=True, video=True):
    return VideoInfo(duration=60, width=w, height=h, fps=25, has_audio=audio, has_video=video)


def test_crop_size_is_the_largest_vertical_window():
    assert media.crop_size(vi(1920, 1080)) == (608, 1080)
    assert media.crop_size(vi(1080, 1920)) == (1080, 1920)
    assert media.crop_size(vi(1000, 1000)) == (562, 1000)
    w, h = media.crop_size(vi(853, 480))
    assert w % 2 == 0 and h % 2 == 0 and abs(w / h - 9 / 16) < 0.01


def test_crop_follows_the_shots_and_stays_inside_the_frame():
    info = vi(1920, 1080)
    assert media.crop_x_expression(info, []) == str((1920 - 608) // 2)
    expr = media.crop_x_expression(info, [(0.0, 0.0), (5.0, 1.0)])
    assert expr == "if(lt(t\\,5.000)\\,0\\,1312)"
    assert media.vertical_crop_filter(info, 0.99) == "crop=608:1080:1312:0"


def test_track_makes_few_steady_shots():
    times = [i * 0.5 for i in range(40)]
    faces = [[(0.3, 0.5, 0.1)] if t < 10 else [(0.7, 0.5, 0.1)] for t in times]
    faces[5] = []  # a missed frame doesn't move the crop
    faces[6] = [(0.9, 0.5, 0.1)]  # nor does one odd detection
    p = reframe.track(times, faces, 0.0)
    assert p.layout == "track" and len(p.shots) == 2
    assert p.shots[0][1] == pytest.approx(0.3) and p.shots[1][1] == pytest.approx(0.7)
    assert 9 <= p.shots[1][0] <= 10.5


def test_track_falls_back_to_fit_without_faces():
    times = [i * 0.5 for i in range(10)]
    assert reframe.track(times, [[]] * 10, 0).layout == "fit"
    assert reframe.track([], [], 0).layout == "fit"


@needs_ffmpeg
def test_probe_reads_video_and_refuses_junk(tmp_path):
    v = media.synth_video(tmp_path / "v.mp4", 3, width=320, height=180)
    info = media.probe(v)
    assert (info.width, info.height) == (320, 180) and info.has_audio and info.has_video
    assert 2.8 < info.duration < 3.3
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"hello")
    with pytest.raises(media.MediaError):
        media.probe(junk)


@needs_ffmpeg
@pytest.mark.parametrize("layout", ["center", "track", "fit"])
def test_render_layouts_make_a_vertical_clip(tmp_path, layout):
    src = media.synth_video(tmp_path / "v.mp4", 6, width=480, height=270)
    info = media.probe(src)
    words = [Word(1 + i * 0.4, 1.3 + i * 0.4, t) for i, t in enumerate("one two three four five six".split())]
    (tmp_path / "c.ass").write_text(ass(chunks(words, 1, 5), 1, 5, 270, 480, hook="Hook", watermark="Made with"))
    out = tmp_path / f"{layout}.mp4"
    media.render(RenderSpec(src, info, 1.0, 5.0, out, tmp_path, "c.ass", layout, [(0.0, 0.2), (2.0, 0.8)],
                            width=270, height=480, preset="ultrafast", crf=30))  # fmt: skip
    got = media.probe(out)
    assert (got.width, got.height) == (270, 480) and got.has_audio
    assert 3.8 < got.duration < 4.3


@needs_ffmpeg
def test_audio_only_podcast_renders_on_a_plain_background(tmp_path):
    src = tmp_path / "pod.m4a"
    r = media.run([*media.FF, "-f", "lavfi", "-i", "sine=frequency=220:duration=5", "-c:a", "aac", str(src)], 60)
    assert r.returncode == 0
    info = media.probe(src)
    assert not info.has_video and info.has_audio
    (tmp_path / "c.ass").write_text(ass([], 0, 3, 270, 480, hook="Listen"))
    out = tmp_path / "out.mp4"
    media.render(RenderSpec(src, info, 0.0, 3.0, out, tmp_path, "c.ass", "fit", [], width=270, height=480,
                            preset="ultrafast"))  # fmt: skip
    got = media.probe(out)
    assert got.has_video and (got.width, got.height) == (270, 480)


def test_sample_video_follows_the_speaker(sample_dir):
    folder, report = sample_dir
    src = folder / "sample.mp4"
    info = media.probe(src)
    assert len(report["highlights"]) == 4 and report["words"] > 200
    words = json.loads((folder / "sample.words.json").read_text())
    assert len(words) == report["words"]
    half = info.duration / 2
    p = reframe.plan(src, info, half - 8, half + 8)
    assert p.layout == "track" and p.face_share > 0.8
    xs = [x for _, x in p.shots]
    assert min(xs) < 0.4 and max(xs) > 0.6  # the portrait moves from the left to the right
