"""Master level, limiter, voice treatments, equaliser bands and movement that follows sound."""

import numpy as np, pytest
from scipy.signal import resample_poly
from dsl.runner import run
from engine import store
from engine.audio import BANDS, RATE, DiskStereo, envelope, limited, loudness, thinned, write_mix
from engine.model import evaluate, ff, folder


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def last(script):
    return ok(script)["results"][-1]


def write(path, y):
    y = np.asarray(y, np.float32)
    raw = path.with_suffix(".raw32")
    (np.repeat(y[:, None], 2, 1) if y.ndim == 1 else y).astype("<f4").tofile(raw)
    ff("-f", "f32le", "-ar", RATE, "-ac", 2, "-i", raw, "-c:a", "pcm_f32le", path)
    raw.unlink()


def project(root):
    return store.load(root / "project.hcut")["current"]


def mixed(root, a=0, b=None, p=None):
    p = p or project(root)
    raw = root / "cache/test.f32"
    write_mix(p, root, a, b or max(c["at"] + c["dur"] for c in p["clips"].values()), raw)
    return np.fromfile(raw, "<f4").reshape(-1, 2)


def between(y):
    """Peak including what lies between the samples."""
    return max(np.abs(resample_poly(y[:, k].astype(float), 8, 1)).max() for k in (0, 1))


def disk(path, y):
    np.asarray(y, "<f4").tofile(path)
    return DiskStereo(path)


def drums(seconds, level=0.9, every=0.5, hum=0.02):
    t = np.arange(int(seconds * RATE)) / RATE
    y = hum * np.sin(2 * np.pi * 220 * t)
    since = t % every
    return y + level * np.exp(-since * 45) * np.sin(2 * np.pi * 70 * since)


# ------------------------------------------------ limiter


def test_no_peak_passes_and_nothing_is_clipped(tmp_path):
    r = np.random.default_rng(1)
    t = np.arange(RATE * 21) / RATE
    y = drums(21) + 0.3 * np.sin(2 * np.pi * (200 + 40 * t) * t) + 0.05 * r.normal(size=len(t))
    y = np.c_[y, 0.7 * np.roll(y, 40)]
    x = disk(tmp_path / "x.f32", y)
    limited(x, tmp_path / "y.f32", 2.5, 0.5)
    z = np.fromfile(tmp_path / "y.f32", "<f4").reshape(-1, 2)
    assert len(z) == len(y) and between(z) <= 0.5 * 1.02 and np.abs(z).max() <= 0.5
    gain = np.abs(z).max(axis=1)[np.abs(y).max(axis=1) > 0.05] / (2.5 * np.abs(y).max(axis=1)[np.abs(y).max(axis=1) > 0.05])
    assert gain.max() <= 1.0001 and gain.min() > 0.1
    # The gain glides. A clipped wave would have flat tops and a jumping gain.
    k = np.abs(z[:, 0]) > 0.02
    ratio = np.where(k, z[:, 0] / np.where(k, 2.5 * y[:, 0], 1), np.nan)
    step = np.abs(np.diff(ratio))
    assert np.nanmax(step) < 0.02
    assert (np.abs(z) >= 0.49999).mean() < 1e-3


def test_quiet_sound_is_only_turned_up(tmp_path):
    y = np.c_[drums(12, 0.1), drums(12, 0.05)]
    limited(disk(tmp_path / "x.f32", y), tmp_path / "y.f32", 3.0, 0.9)
    z = np.fromfile(tmp_path / "y.f32", "<f4").reshape(-1, 2)
    assert np.abs(z - 3 * y).max() < 1e-6


def test_a_part_equals_the_same_part_of_the_whole(root):
    write(root / "assets/d.wav", drums(25))
    ok("PROJECT new x 320x180 25fps\nIMPORT d.wav AS d\nCLIP add d ON A1 AS a\nAUDIO master LUFS -12 PEAK -1")
    whole = mixed(root)
    part = mixed(root, 9.3, 14.1)  # Crosses the block border at 10 s
    want = whole[round(9.3 * RATE) : round(14.1 * RATE)]
    assert np.abs(part - want).max() < 0.004


# ------------------------------------------------ master


@pytest.mark.parametrize("target", [-14, -9, -23])
def test_master_reaches_its_level_without_clipping(root, target):
    write(root / "assets/d.wav", drums(12))
    ok(f"PROJECT new x 320x180 25fps\nIMPORT d.wav AS d\nCLIP add d ON A1 AS a\nAUDIO master LUFS {target} PEAK -1")
    y = mixed(root)
    assert loudness(y) == pytest.approx(target, abs=0.4)
    assert between(y) <= 10 ** (-1 / 20) * 1.002  # A decibel below full scale, between samples too
    ok("AUDIO master off")
    assert "master" not in project(root) and loudness(mixed(root)) < -14


def test_master_is_remembered_until_the_sound_changes(root, monkeypatch):
    from engine import audio

    write(root / "assets/d.wav", drums(6))
    ok("PROJECT new x 320x180 25fps\nIMPORT d.wav AS d\nCLIP add d ON A1 AS a\nTEXT add Hi AS t DUR 2\nAUDIO master LUFS -14")
    mixed(root)
    count, real = [], audio.limited
    monkeypatch.setattr(audio, "limited", lambda *a, **k: (count.append(1), real(*a, **k)))
    mixed(root)
    assert len(count) == 1  # Only the output itself
    ok("SET t TEXT Bye")
    mixed(root)
    assert len(count) == 2
    ok("SET a VOLUME 0.4")
    assert loudness(mixed(root)) == pytest.approx(-14, abs=0.4) and len(count) > 4


def test_export_and_check_use_the_master(root):
    write(root / "assets/d.wav", drums(8))
    ok("PROJECT new x 320x180 25fps\nIMPORT d.wav AS d\nCLIP add d ON A1 AS a\nSHAPE add circle DUR 8\nBRIEF set '{\"loudness\":{\"target\":-14,\"within\":0.7}}'")
    assert not last("CHECK")["passed"]
    r = last("CHECK fix")
    assert r["passed"] and project(root)["master"]["lufs"] == -14, r
    assert last("QUALITY")["counts"]["error"] == 0
    r = last("EXPORT a.mp4\nVERIFY a.mp4")
    assert r["verdict"] in ("PASS", "WARNING") and next(c for c in r["checks"] if c["check"] == "sound_matches")["status"] == "PASS"
    assert last("CHECK a.mp4")["passed"]


# ------------------------------------------------ filters


def spectrum(y, lo, hi):
    f = np.fft.rfftfreq(len(y), 1 / RATE)
    return float(np.sqrt((np.abs(np.fft.rfft(y[:, 0])[(f >= lo) & (f < hi)]) ** 2).sum()))


def test_equaliser_bands_and_filters(root):
    noise = np.random.default_rng(3).normal(size=RATE * 4) * 0.1
    write(root / "assets/n.wav", noise)
    ok("PROJECT new x 320x180 25fps\nIMPORT n.wav AS n\nCLIP add n ON A1 AS a")
    plain = mixed(root)
    db = lambda y, lo, hi: 20 * np.log10(spectrum(y, lo, hi) / spectrum(plain, lo, hi))
    ok('AUDIO dsp a eq "200,1.4,-12;4000,1.4,9"')
    y = mixed(root)
    assert db(y, 190, 210) == pytest.approx(-12, abs=1) and db(y, 3900, 4100) == pytest.approx(9, abs=1)
    assert abs(db(y, 900, 1000)) < 1.5
    ok("AUDIO dsp a eq 1000,1,-6")
    assert project(root)["clips"]["a"]["dsp"]["eq"] == [1000, 1, -6]  # One band is stored as before
    ok("AUDIO dsp a eq off\nAUDIO dsp a highpass 400\nAUDIO dsp a lowpass 3000")
    y = mixed(root)
    assert db(y, 60, 100) < -15 and db(y, 9000, 12000) < -12 and abs(db(y, 1000, 1200)) < 1
    for bad in ("eq 5,1", "eq 100,0,3", "highpass 5", "gate 4", "voice robot", "fuzz 3"):
        assert run(f"AUDIO dsp a {bad}")["status"] == "error", bad


def test_noise_reduction_keeps_the_time(root):
    """FFmpeg's filter answers 25 ms late. Lips and voice would part."""
    t = np.arange(RATE * 4) / RATE
    y = np.random.default_rng(2).normal(size=len(t)) * 0.002
    beats = [0.5, 1.4, 2.6, 3.985]  # The last one just before the end
    for at in beats:
        y += 0.6 * np.exp(-(((t - at) / 0.004) ** 2)) * np.sin(2 * np.pi * 900 * (t - at))
    write(root / "assets/v.wav", y)
    ok("PROJECT new x 320x180 25fps\nIMPORT v.wav AS v\nCLIP add v ON A1 AS a")
    for treatment in ("denoise 12", "voice clean", "voice bright"):
        ok(f"AUDIO dsp a denoise off\nAUDIO dsp a voice off\nAUDIO dsp a {treatment}")
        z = np.abs(mixed(root)[:, 0])
        assert len(z) == len(y)
        for at in beats:
            i = round(at * RATE)
            part = z[max(0, i - 2400) : i + 2400]
            found = max(0, i - 2400) + int(np.argmax(part))
            assert abs(found - i) < 0.002 * RATE and part.max() > 0.2, (treatment, at, (found - i) / RATE)


def test_voice_treatment_lowers_noise_between_words(root):
    t = np.arange(RATE * 8) / RATE
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12)) * 0.12
    voice *= np.clip(np.sin(2 * np.pi * 0.5 * t) * 6, 0, 1)  # One second on, one second off
    noise = np.random.default_rng(5).normal(size=len(t)) * 0.02
    write(root / "assets/v.wav", voice + noise)
    ok("PROJECT new x 320x180 25fps\nIMPORT v.wav AS v\nCLIP add v ON A1 AS a")

    def distance():
        y = mixed(root)[:, 0]
        loud, quiet = (np.sqrt((np.concatenate([y[int((s + a) * RATE) : int((s + b) * RATE)] for s in (2, 4, 6)]) ** 2).mean()) for a, b in ((0.2, 0.8), (1.3, 1.8)))
        return 20 * np.log10(loud / quiet)

    before = distance()
    for name in ("clean", "warm", "bright"):
        ok(f"AUDIO dsp a voice {name}")
        assert distance() > before + 15, name
    ok("AUDIO dsp a voice phone")
    y = mixed(root)
    assert spectrum(y, 60, 200) < 0.1 * spectrum(y, 300, 3000)
    ok("AUDIO dsp a voice off")
    assert distance() == pytest.approx(before, abs=0.1)


# ------------------------------------------------ movement that follows sound


def test_a_value_follows_the_bass(root):
    bass, bell = drums(6, 0.9, 1.0, 0), np.zeros(6 * RATE)
    t = np.arange(len(bell)) / RATE
    bell += 0.5 * np.sin(2 * np.pi * 6000 * t) * np.exp(-((t + 0.5) % 1.0) * 30)
    write(root / "assets/m.wav", bass + bell)
    ok("PROJECT new x 320x180 30fps\nIMPORT m.wav AS m\nCLIP add m ON A1 AT 0.4 AS music\nSHAPE add circle AS dot AT 0 DUR 6")
    ok("KEYFRAME audio dot.scale FROM music BAND bass LOW 1 HIGH 1.5 FALL 0.1")
    keys = project(root)["clips"]["dot"]["keys"]["scale"]
    at = lambda x: evaluate(keys, x)
    for beat in (0.4, 1.4, 2.4, 3.4):
        assert at(beat + 0.03) > 1.35 and at(beat + 0.45) < 1.1, beat
    assert at(0.2) == pytest.approx(1, abs=0.02) and len(keys) < 250
    ok("KEYFRAME audio dot.opacity FROM music BAND high LOW 0.2 HIGH 1")
    high = project(root)["clips"]["dot"]["keys"]["opacity"]
    assert evaluate(high, 0.93) > 0.8 and evaluate(high, 1.38) < 0.4
    for bad in ("dot.scale", "dot.scale FROM dot", "dot.color FROM music", "dot.scale FROM music BAND loud", "dot.scale FROM music FALL 9"):
        assert run("KEYFRAME audio " + bad)["status"] == "error", bad


def test_envelopes_do_not_depend_on_the_length(tmp_path):
    y = np.c_[drums(24), drums(24)].astype(np.float32)
    whole = envelope(disk(tmp_path / "a.f32", y))
    assert len(whole) == 24 * 60
    peaks = [i for i in range(1, len(whole) - 1) if whole[i] > 0.8 and whole[i] >= whole[i - 1] and whole[i] > whole[i + 1]]
    assert len(peaks) >= 40 and all(min(i % 30, 30 - i % 30) <= 2 for i in peaks)
    assert all(np.isfinite(envelope(disk(tmp_path / "b.f32", y[: n]), b)).all() for n in (10, 3000) for b in BANDS)
    t = np.linspace(0, 1, 200)
    keep = thinned(t, np.abs(t - 0.5), 0.001)
    assert len(keep) <= 5


def test_a_voice_in_one_ear_is_heard_in_both(root):
    t = np.arange(2 * RATE) / RATE
    voice, other = 0.4 * np.sin(2 * np.pi * 400 * t), 0.1 * np.sin(2 * np.pi * 900 * t)
    write(root / "assets/one.wav", np.stack([voice, other], 1))
    ok("PROJECT new T 64x64 30fps\nIMPORT one.wav AS one\nCLIP add one ON A1 AT 0 AS x")
    for side, want in (("left", voice), ("right", other), ("mix", (voice + other) / 2)):
        ok("AUDIO dsp x mono " + side)
        y = mixed(root)[RATE // 2 : RATE]
        assert np.abs(y[:, 0] - y[:, 1]).max() < 1e-5 and np.abs(y[:, 0] - want[RATE // 2 : RATE]).max() < 2e-3, side
    ok("AUDIO dsp x mono off")
    y = mixed(root)
    assert np.abs(y[:, 0] - voice[: len(y)]).max() < 2e-3 and np.abs(y[:, 1] - other[: len(y)]).max() < 2e-3
    assert run("AUDIO dsp x mono up")["status"] == "error"
    write(root / "assets/single.wav", voice)  # A recording with one channel has no other side
    ff("-i", root / "assets/single.wav", "-ac", 1, root / "assets/mono.wav")
    ok("IMPORT mono.wav AS mono\nCLIP delete x\nCLIP add mono ON A1 AT 0 AS m\nAUDIO dsp m mono left")
    assert np.abs(mixed(root)[RATE // 2 : RATE]).max() > 0.2
