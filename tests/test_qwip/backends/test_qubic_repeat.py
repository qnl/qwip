"""Tests of repeats on Qubic. The compiled programs are executed by a simple model of
the processor and compared with those of timelines in which the body is repeated
explicitly."""

import numpy as np
import pytest

try:
    import distproc.command_gen as cg

    from qwip.backends.qubic import QubicCompiler
except ImportError:
    pytest.skip("Qubic dependencies not installed.", allow_module_level=True)

from qwip.sequencer import (
    CWWaveform,
    Frame,
    GaussianWaveform,
    ModulatedWaveform,
    RepeatOperation,
    Sequence,
    SquareWaveform,
    Timeline,
    VirtualZWaveform,
    active_reset,
)
from qwip.sequencer.compilation import ChannelInfo, DeviceInfo

PHASE_STEPS = 2 ** cg.pulse_field_widths["phase"]
CLK = 2e-9


@pytest.fixture
def compiler():
    def device(kind, subchannel, sample_rate, envelope_sample_rate):
        return DeviceInfo.from_channels(
            [
                ChannelInfo(
                    f"Q{i}.{kind}", index=i, subchannel=subchannel, read=kind == "rdlo"
                )
                for i in range(8)
            ],
            sample_rate=sample_rate,
            envelope_sample_rate=envelope_sample_rate,
            name=f"b0_c0_{kind}",
            dtype=np.complex64,
        )

    frames = {f"Q{i}.freq_GE": Frame((5 + 0.1 * i) * 1e9) for i in range(8)} | {
        f"Q{i}.readfreq": Frame((6.4 + 0.1 * i) * 1e9) for i in range(8)
    }
    devices = [
        device("qdrv", 0, 8e9, 8e9),
        device("rdrv", 1, 8e9, 0.5e9),
        device("rdlo", 2, 2e9, 0.5e9),
    ]
    return QubicCompiler.from_devices(devices, frames=frames)


def pulse(channel, frame, width, phase=0, envelope=GaussianWaveform):
    return ModulatedWaveform(
        envelope=envelope(width=width),
        modulation=CWWaveform(
            channel=channel, frequency=frame, phase=phase, hardware_modulation=True
        ),
    )


def x90(phase=0, qubit="Q0", width=20e-9, z=-0.9675):
    """An X90 with virtual-Z gates of `z` degrees before and after it."""
    frame = f"{qubit}.freq_GE"
    virtual_z = VirtualZWaveform(frame=frame, channel=f"{qubit}.qdrv", phase=z)
    return Timeline.fromtuples(
        [
            (0, virtual_z),
            (0, pulse(f"{qubit}.qdrv", frame, width, phase)),
            (width, virtual_z),
        ],
        width=width,
    )


def readout(qubit="Q0"):
    frame = f"{qubit}.readfreq"
    return Timeline.fromtuples(
        [
            (0, pulse(f"{qubit}.rdrv", frame, 1e-6, envelope=SquareWaveform)),
            (200e-9, pulse(f"{qubit}.rdlo", frame, 1e-6, envelope=SquareWaveform)),
        ],
        width=1.2e-6,
    )


class FakeDB:
    def load_pulse(self, name):
        qubit, kind = name.split("_")
        return x90(qubit=qubit) if kind == "X90" else readout(qubit)


def repeat(layers, n):
    return RepeatOperation(body=Timeline.from_layers(layers), n=n)


def cpmg(n, delay="delay"):
    return Timeline.from_layers(
        [x90(), repeat([delay, x90(90), x90(90)], n), delay, x90(), 50e-9, readout()]
    )


def execute(program, fpga_config, results=()):
    """Executes the program of one core.

    Args:
        program: The assembly instructions.
        fpga_config: The instruction durations.
        results: Measurement results returned by successive conditional jumps.

    Returns:
        A list of `(time, channel, phase, amplitude, save_result)` for all pulses,
        with the time in clock cycles and the phase in units of 2 pi / `PHASE_STEPS`.
    """
    labels = {
        ins["dest_label"]: i
        for i, ins in enumerate(program)
        if ins["op"] == "jump_label"
    }
    results = iter(results)
    regs, dtypes = {}, {}
    pulses = []
    clock_offset = time = i = 0
    while i < len(program):
        ins = program[i]
        jump = False
        match ins["op"]:
            case "pulse" | "idle":
                key = "start_time" if ins["op"] == "pulse" else "end_time"
                trigger = ins[key] - clock_offset
                assert trigger >= time, f"{ins} is reached at {time}"
                time = trigger + fpga_config.pulse_load_clks
                if ins["op"] == "pulse":
                    phase = ins["phase"]
                    word = (
                        regs[phase]
                        if isinstance(phase, str)
                        else cg.get_phase_word(phase)
                    )
                    pulses.append(
                        (
                            trigger,
                            ins["dest"],
                            word % PHASE_STEPS,
                            ins["amp"],
                            ins.get("save_result"),
                        )
                    )
            case "declare_reg":
                regs[ins["name"]] = 0
                dtypes[ins["name"]] = ins["dtype"]
            case "reg_alu":
                value = ins["in0"]
                if dtypes[ins["out_reg"]] == "phase":
                    value = cg.get_phase_word(value)
                if ins["alu_op"] == "add":
                    value += regs[ins["in1_reg"]]
                regs[ins["out_reg"]] = value
                time += fpga_config.alu_instr_clks
            case "inc_qclk":
                clock_offset += ins["in0"]
                time += fpga_config.alu_instr_clks
            case "jump_cond":
                assert ins["alu_op"] == "ge"
                jump = ins["in0"] > regs[ins["in1_reg"]]
                time += fpga_config.jump_cond_clks
            case "jump_i":
                jump = True
                time += fpga_config.jump_cond_clks
            case "jump_fproc":
                jump = ins["in0"] == next(results)
                time += fpga_config.jump_fproc_clks
        i = labels[ins["jump_label"]] if jump else i + 1
    return pulses


def check(compiler, seq, results=(), phase_tol=1, time_tol=0, **kwargs):
    """Compares a sequence with one in which all repeats are written out.

    Args:
        results: See `execute`.
        phase_tol: The largest allowed phase difference, in units of
            2 pi / `PHASE_STEPS`.
        time_tol: The largest allowed time difference in clock cycles.
        **kwargs: Passed to the compiler.

    Returns:
        The executable of the sequence, and that of the reference.
    """
    if isinstance(seq, Timeline):
        seq = Sequence([seq])
    reference = []
    for tmln in seq.flat:
        tmln = tmln.copy()
        tmln.resolve()
        reference.append(tmln.expand_repeats())

    (exe,) = compiler.compile(seq, cw_threshold=None, **kwargs)
    (ref,) = compiler.compile(Sequence(reference), cw_threshold=None, **kwargs)

    assert exe.reads_per_timeline == ref.reads_per_timeline
    assert exe.repetition_delay == ref.repetition_delay
    assert exe.program.program.keys() == ref.program.program.keys()
    # Programs with loops can start later.
    start, ref_start = (
        min(
            ins["start_time"]
            for program in e.program.program.values()
            for ins in program
            if ins["op"] == "pulse"
        )
        for e in (exe, ref)
    )
    for core, program in exe.program.program.items():
        pulses = execute(program, compiler.fpga_config, results)
        expected = execute(ref.program.program[core], compiler.fpga_config, results)
        assert len(pulses) == len(expected)
        for p, e in zip(pulses, expected):
            assert abs((p[0] - start) - (e[0] - ref_start)) <= time_tol
            assert (p[1], *p[3:]) == (e[1], *e[3:])
            half = PHASE_STEPS // 2
            assert abs((p[2] - e[2] + half) % PHASE_STEPS - half) <= phase_tol
    return exe, ref


def count_ops(exe, op, qubit="Q0"):
    """Returns the number of instructions of type `op` on the core of `qubit`."""
    (program,) = (
        p for core, p in exe.program.program.items() if f"{qubit}.qdrv" in core
    )
    return sum(ins["op"] == op for ins in program)


@pytest.mark.parametrize("n", [0, 1, 2, 50])
def test_cpmg(compiler, n):
    exe, ref = check(compiler, cpmg(n, 100e-9), phase_tol=1 + n)

    assert count_ops(exe, "pulse") == 4 + (2 if n else 0)
    assert count_ops(ref, "pulse") == 4 + 2 * n


def test_delay_sweep(compiler):
    """Repeats that are too short for the loop instructions are unrolled."""
    seq = Sequence.sweep(cpmg(5), delay=np.array([0, 20e-9, 22e-9, 1e-6]))
    exe, _ = check(compiler, seq, phase_tol=6)

    assert count_ops(exe, "jump_cond") == 2


def test_long_sweep(compiler):
    """The number of loops in a program can exceed the number of registers."""
    seq = Sequence.sweep(cpmg(5), delay=100e-9 + 2e-9 * np.arange(40))
    exe, _ = check(compiler, seq, phase_tol=6)

    assert count_ops(exe, "jump_cond") == 40


def test_sweep_number_of_repetitions(compiler):
    seq = Sequence.sweep(cpmg("n", 100e-9), n=np.arange(4))
    exe, _ = check(compiler, seq, phase_tol=4, reset_delay=20e-6)

    assert count_ops(exe, "jump_cond") == 3


def test_nested(compiler):
    inner = repeat([100e-9, x90(90)], 3)
    outer = repeat([x90(), inner, 100e-9, x90(45), 100e-9], 4)
    tmln = Timeline.from_layers([x90(), 100e-9, outer, x90(), readout()])
    exe, _ = check(compiler, tmln, phase_tol=20)

    assert count_ops(exe, "jump_cond") == 2


def test_readout_in_loop(compiler):
    body = [[x90(), x90(qubit="Q1")], [readout(), readout("Q1")], 500e-9]
    tmln = Timeline.from_layers([repeat(body, 6), readout()])
    exe, _ = check(compiler, Sequence([tmln, readout(), tmln.copy()]), phase_tol=7)

    assert exe.reads_per_timeline == (7, 1, 7)
    assert count_ops(exe, "jump_cond") == count_ops(exe, "jump_cond", "Q1") == 2


def test_active_reset_in_loop(compiler):
    reset = active_reset(FakeDB(), "Q0", n_resets=2, threshold=12)
    tmln = Timeline.from_layers([repeat([reset, x90(), readout(), 200e-9], 3), x90()])
    exe, _ = check(compiler, tmln, results=[1, 0, 0, 0, 1, 1], phase_tol=4)

    assert exe.reads_per_timeline == (3,)
    assert exe.assembly.write_registers == {"b0:thresh_c0_rdlo_0": 12}


def test_simultaneous_operations(compiler):
    """Only operations on the same processor core prevent a loop."""
    tmln = cpmg(5, 200e-9)
    tmln.add(repeat([300e-9, x90(qubit="Q1")], 3), 100e-9)
    tmln.add(x90(qubit="Q2"), 500e-9)
    exe, _ = check(compiler, tmln, phase_tol=6)
    assert count_ops(exe, "jump_cond") == count_ops(exe, "jump_cond", "Q1") == 1

    tmln.add(pulse("Q0.rdrv", "Q0.readfreq", 20e-9), 550e-9)
    exe, _ = check(compiler, tmln, phase_tol=6)
    assert count_ops(exe, "jump_cond") == 0
    assert count_ops(exe, "jump_cond", "Q1") == 1


def test_simultaneous_readout_and_virtual_z(compiler):
    """Virtual-Z gates are applied in order if other pulses consist of several
    segments."""
    tmln = Timeline.from_layers([repeat([x90(), 100e-9], 5), x90()])
    tmln.add(readout("Q1"))
    exe, _ = check(compiler, tmln, phase_tol=6)
    pulses = execute(
        exe.program.program[("Q0.qdrv", "Q0.rdrv", "Q0.rdlo")], compiler.fpga_config
    )

    expected = np.deg2rad(-0.9675 * (1 + 2 * np.arange(6))) * PHASE_STEPS / (2 * np.pi)
    np.testing.assert_allclose(
        [p[2] for p in pulses], expected % PHASE_STEPS, atol=1 + len(pulses)
    )


@pytest.mark.parametrize("n,looped", [(2, True), (3, False), (40, False)])
def test_period_not_a_multiple_of_the_clock(compiler, n, looped):
    """The period is 0.2 clock cycles longer than a multiple of the clock."""
    exe, _ = check(compiler, cpmg(n, 100.4e-9), phase_tol=1 + n, time_tol=1)

    assert count_ops(exe, "jump_cond") == looped


def test_repeat_in_reset_pulse(compiler):
    """The conditional pulse of a reset leaves the frames unchanged."""
    reset = active_reset(FakeDB(), "Q0", n_resets=1)
    x_pulse = Timeline.from_layers([repeat([x90(), 100e-9], 2)])
    reset = reset.evolve(x_pulse=x_pulse)
    check(compiler, Timeline.from_layers([reset, 1e-6, x90()]), results=[1])
