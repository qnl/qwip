import numpy as np
import pytest

import qwip
from qwip.sequencer import (
    Operation,
    RepeatOperation,
    Sequence,
    SquareWaveform,
    Timeline,
)
from qwip.sequencer.compilation import ChannelInfo, DeviceInfo, QWiPCompiler


def make_repeat(n=3, delay="delay", channel="Q0.qdrv"):
    pulse = SquareWaveform(width=20e-9, channel=channel)
    return RepeatOperation(body=Timeline.from_layers([pulse, delay]), n=n)


def test_width():
    assert make_repeat(delay=80e-9).width == pytest.approx(300e-9)
    assert make_repeat().resolve(delay=80e-9).width == pytest.approx(300e-9)
    assert make_repeat(n=0, delay=80e-9).width == 0


@pytest.mark.parametrize("n", [-1, 1.5])
def test_invalid_n_raises(n):
    with pytest.raises(ValueError, match="nonnegative integer"):
        make_repeat(n=n)


def test_body_without_width_raises():
    with pytest.raises(ValueError, match="needs a width"):
        RepeatOperation(body=Timeline(), n=2)


def test_resolve():
    op = make_repeat(n="n")
    assert op.variables() == {"n", "delay"}

    partial = op.resolve(n=4)
    assert partial.n == 4
    assert partial.variables() == {"delay"}
    resolved = partial.resolve(delay=80e-9)
    assert resolved.variables() == set()
    assert resolved.width == pytest.approx(400e-9)

    # The original is not modified.
    assert op.variables() == {"n", "delay"}


def test_resolve_with_constraints():
    op = make_repeat()
    op.body.add_constraints(delay="2 * x")

    resolved = op.resolve(x=40e-9)
    assert resolved.variables() == set()
    assert resolved.width == pytest.approx(300e-9)


def test_timeline_variables():
    tmln = Timeline.from_layers([make_repeat(n="n"), "delay"])
    assert tmln.variables() == {"n", "delay"}

    tmln.rename_variables(lambda name: {"delay": "tau"}.get(name, name))
    assert tmln.variables() == {"n", "tau"}

    tmln.substitute(n=2, tau=80e-9)
    assert float(tmln.width) == pytest.approx(280e-9)


def test_channels():
    tmln = Timeline.from_layers([make_repeat(delay=0)])
    assert tmln.channels == {"Q0.qdrv"}

    tmln.assign_channels(**{"Q0.qdrv": "Q1.qdrv"})
    assert tmln.channels == {"Q1.qdrv"}
    assert tmln.operations[0].body.operations[0].channel == "Q1.qdrv"


def test_round_trip():
    op = make_repeat(n="n")
    structured = qwip.converter.structure(qwip.converter.unstructure(op), Operation)

    assert isinstance(structured, RepeatOperation)
    assert structured.n == op.n
    assert structured.width == op.width
    assert structured.body == op.body


def test_expand_repeats():
    inner = make_repeat(n=2, delay=0)
    outer = RepeatOperation(body=Timeline.from_layers([inner, 60e-9]), n=2)
    tmln = Timeline.from_layers([50e-9, outer])

    expanded = tmln.expand_repeats()
    np.testing.assert_allclose(
        [float(loc) for loc in expanded.locations], [50e-9, 70e-9, 150e-9, 170e-9]
    )
    assert expanded.width == tmln.width
    assert expanded.channels == tmln.channels
    assert expanded.expand_repeats() is expanded

    with pytest.raises(ValueError, match="not resolved"):
        Timeline.from_layers([make_repeat(n="n")]).expand_repeats()


def test_sampled_compiler():
    """Compilers without loops play copies of the body."""
    device = DeviceInfo.from_channels(
        [ChannelInfo("Q0.qdrv", index=0)], name="awg", sample_rate=1e9
    )
    compiler = QWiPCompiler.from_devices([device])
    tmln = Timeline.from_layers([make_repeat(delay=80e-9), 50e-9])

    waveforms = []
    for t in (tmln, tmln.expand_repeats()):
        (exe,) = compiler.compile(Sequence([t.copy()]))
        (program,) = exe.programs.values()
        waveforms.append(program.waveforms[0][0])
    np.testing.assert_array_equal(*waveforms)
    assert np.count_nonzero(waveforms[0]) >= 3 * 19


def test_plot():
    import matplotlib.pyplot as plt

    from qwip.sequencer.timeline import TimelinePlotter

    fig = TimelinePlotter().plot(Timeline.from_layers([make_repeat(delay=80e-9)]))
    assert len(fig.axes[0].collections) == 3
    plt.close(fig)
