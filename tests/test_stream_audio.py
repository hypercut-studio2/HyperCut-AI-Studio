import numpy as np
from engine import spectral as fx


def test_bounded_analysis(monkeypatch):
    rng = np.random.default_rng(18)
    x = rng.normal(0, 0.1, (480000, 2)).astype("f")
    pos = np.linspace(0, len(x) - 1, 410019)
    settings = dict(vocals=0.7, formant=2)
    from scipy.signal import stft as transform, istft

    data = fx._effect(x, settings)
    spec = transform(data.T, nperseg=2048, noverlap=1792)[2]
    steps = np.r_[pos[::256], pos[-1]] / 256
    advance = 2 * np.pi * 256 * np.arange(1025) / 2048
    phase = np.angle(spec[:, :, 0]).astype(float)
    out = np.zeros((2, 1025, len(steps)), np.complex64)
    for i, q in enumerate(steps):
        k = int(q)
        a, b = spec[:, :, k], spec[:, :, k + 1]
        out[:, :, i] = ((1 - (q - k)) * abs(a) + (q - k) * abs(b)) * np.exp(1j * phase)
        diff = np.angle(b) - np.angle(a) - advance
        phase += advance + diff - 2 * np.pi * np.round(diff / (2 * np.pi))
    ref = istft(out, nperseg=2048, noverlap=1792)[1].T[: len(pos)]
    stft = fx.stft

    def check(x, *a, **kw):
        assert x.shape[-1] < 150000
        return stft(x, *a, **kw)

    monkeypatch.setattr(fx, "stft", check)
    actual = fx.locked(fx.spectral(x, settings), pos)
    np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=0)


def test_stream_nested_pitch(tmp_path):
    from engine.audio import ff, mix, write_mix, pcm

    ff("-f", "lavfi", "-i", "sine=r=48000:f=470:d=9", tmp_path / "s.wav")
    c = dict(
        track="A",
        at=0,
        dur=9,
        length=9,
        span=9,
        offset=0,
        keys={},
        asset="a",
        preserve=True,
        remap=[[0, 0, "linear"], [0.4, 0.25, "linear"], [1, 1, "linear"]],
        dsp={"formant": 2, "vocals": 0.4},
    )
    c["in"] = 0
    p = dict(
        tracks={"A": {}}, assets={"a": dict(path="s.wav", audio=True)}, clips={"s": c}
    )
    seq = dict(
        p, clips={"n": dict(c, sequence=p, preserve=False, dsp={}, reverse=True)}
    )
    expected = mix(seq, tmp_path, 0, 9)
    write_mix(seq, tmp_path, 0, 9, tmp_path / "mix")
    actual = np.fromfile(tmp_path / "mix", "<f4").reshape(-1, 2)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
