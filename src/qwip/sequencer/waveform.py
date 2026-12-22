import itertools as it
from collections import defaultdict
from functools import lru_cache
from numbers import Number, Real
from typing import TYPE_CHECKING, Any, Literal, Self

import attrs
import matplotlib.pyplot as plt
import numpy as np
import sympy as sym
from attrs import field, validators
from cattr import Converter
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
from matplotlib.transforms import ScaledTranslation
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import convolve
from scipy.signal.windows import dpss

import qwip
from qwip._cattr import make_attrs_structure_fn, make_attrs_unstructure_fn
from qwip.attrs import qfrozen
from qwip.attrs.serialization import _TypeConverter
from qwip.defaults import dynamic_default
from qwip.sequencer.phase_tracker import Frame, PhaseJump, PhaseTracker
from qwip.sequencer.utils import (
    LinearExpression,
    NumberOrExpression,
    _to_python_number,
    _variable_substitution,
)
from qwip.typing import is_union_type
from qwip.utils import deprecated

if TYPE_CHECKING:
    from qwip.sequencer.timeline import Timeline

REGISTERED_OPERATIONS: dict[str, "Operation"] = dict()


def register_operation(cls) -> type:
    if not issubclass(cls, Operation):
        raise TypeError(f"Registered operations must subclass {Operation}.")

    REGISTERED_OPERATIONS[cls.__name__] = cls

    return cls


@qfrozen
class Operation:
    name: str = field(metadata=dict(allow_override=False))

    @property
    def channel(self) -> str:
        return ""

    @property
    def channels(self) -> set[str]:
        """The names of all channels used by the operation."""
        return {self.channel} if self.channel else set()

    @property
    def resolved(self) -> bool:
        """True if an Operation contains no variables.

        Returns:
            A boolean that specifies if a waveform has any variables.
        """
        return not bool(self.variables())

    @name.default
    def _default_name(self):
        return type(self).__name__

    def __copy__(self) -> Self:
        """Overrides copy for Operation instances.

        Since Operations are immutable and only contain references
        to other immutable objects we just return self instead of
        unnecessarily creating new objects.

        Returns:
            The Operation object.
        """
        return self

    def __deepcopy__(self, memo) -> Self:
        """Overrides deepcopy for Operation instances.

        Since Operations are immutable and only contain references
        to other immutable objects we just return self instead of
        unnecessarily creating new objects.

        Returns:
            The Operation object.
        """
        return self

    @classmethod
    @lru_cache
    def evolvable(cls) -> set[str]:
        return set((f.name for f in attrs.fields(cls) if f.init))

    def resolve(self, **variable_map) -> Self:
        from qwip.sequencer.timeline import Timeline

        variable_map = {k: v for k, v in variable_map.items() if k in self.variables()}

        if not variable_map:
            return self

        to_update = {}

        for f in attrs.fields(type(self)):
            if not f.init:
                continue

            orig = getattr(self, f.name)

            match orig:
                case Operation():
                    to_update[f.name] = orig.resolve(**variable_map)
                case sym.Expr():
                    to_update[f.name] = _variable_substitution(orig, variable_map)
                case LinearExpression():
                    converted = {}
                    for k, v in variable_map.items():
                        if k not in orig.variables(return_string=True):
                            continue

                        v = qwip.converter.unstructure(v)
                        if isinstance(v, str):
                            converted[k] = type(orig).from_string(v)
                        else:
                            converted[k] = v
                    to_update[f.name] = orig.resolve(**converted)
                case Timeline() if set(variable_map) & orig.variables():
                    new = orig.copy()
                    new.resolve(**variable_map, inplace=True)
                    to_update[f.name] = new

        if not to_update:
            return self

        return attrs.evolve(self, **to_update)

    def assign_channel(self, new_channel, /) -> Self:
        """Returns a modified waveform with a new channel."""
        raise NotImplementedError(
            f"Cannot assign channel for object of type {type(self)}"
        )

    def evolve(self, **updates):
        # Separate out fields that are also operations.
        groupby = it.groupby(
            attrs.fields(type(self)),
            key=lambda f: isinstance(getattr(self, f.name), Operation),
        )

        field_names = dict(waveform=[], other=[])
        for k, fields in groupby:
            if k:
                field_names["waveform"] += [f.name for f in fields]
            else:
                field_names["other"] += [f.name for f in fields]

        wave_name_set = set(field_names["waveform"])
        # Pull out nested updates
        nested_updates = defaultdict(dict)
        for key in list(updates):
            if "_" not in key:
                continue

            # Need to handle field names that also contain '_'
            tokens = key.split("_")
            combined_tokens = it.accumulate(tokens, lambda acc, x: f"{acc}_{x}")

            for i, name in enumerate(combined_tokens):
                if name not in wave_name_set:
                    continue

                subkey = "_".join(tokens[i + 1 :])
                if subkey:
                    nested_updates[name][subkey] = updates.pop(key)

                break

        to_update = dict()
        # First make pass through non-nested attributes
        for name in field_names["other"]:
            if name in updates and name in self.evolvable():
                to_update[name] = updates.pop(name)

        for name in field_names["waveform"]:
            if name in updates and name in self.evolvable():
                to_update[name] = updates[name]
            else:
                old = getattr(self, name)
                updates_to_wave = updates | nested_updates[name]
                to_update[name] = old.evolve(**updates_to_wave)

        return attrs.evolve(self, **to_update)

    @lru_cache
    def variables(self) -> frozenset[str]:
        """Returns the set of variables referenced in the waveform."""
        from qwip.sequencer.timeline import Timeline

        varset = set()

        for f in attrs.fields(type(self)):
            var = getattr(self, f.name)

            match var:
                case Operation():
                    varset.update(var.variables())
                case Timeline():
                    varset.update(var.variables())
                case sym.Expr():
                    varset.update(s.name for s in var.free_symbols)
                case LinearExpression():
                    varset.update(var.variables(return_string=True))
                case _:
                    ...

        return frozenset(varset)

    def __contains__(self, var: str) -> bool:
        """Returns whether a variable is referenced in the waveform."""
        return var in self.variables()


@register_operation
@qfrozen
class TimedOperation(Operation):
    t0: NumberOrExpression = 0
    width: NumberOrExpression = 0
    channel: str = field(
        default="",
        metadata=dict(allow_override=False),
    )

    def assign_channel(self, new_channel, /) -> Self:
        """Returns a modified waveform with a new channel."""
        return self.evolve(channel=new_channel)


@register_operation
@qfrozen
class BranchOperation(TimedOperation):
    left: "qwip.sequencer.timeline.Timeline | None" = field(
        default=None, eq=id, metadata=dict(allow_override=False)
    )
    right: "qwip.sequencer.timeline.Timeline | None" = field(
        default=None, eq=id, metadata=dict(allow_override=False)
    )


@register_operation
@qfrozen
class ResetOperation(TimedOperation):
    """High-level active-reset gate.

    Lowered by hardware backends into a sequence of measurement +
    measurement-conditioned pi pulses. `channel` must be the readout
    acquisition channel (e.g. ``Q1.rdlo``); its ``ChannelInfo.index``
    becomes the FPROC ``func_id`` that the conditional branch reads.

    When ``measure_first`` is False, the first round skips its measurement
    and reuses the discrimination result latched by an earlier measurement
    in the parent timeline.
    """

    measurement: "qwip.sequencer.timeline.Timeline | None" = field(
        default=None, eq=id, metadata=dict(allow_override=False)
    )
    x_pulse: "qwip.sequencer.timeline.Timeline | None" = field(
        default=None, eq=id, metadata=dict(allow_override=False)
    )
    n_resets: int = field(default=2, metadata=dict(allow_override=False))
    measure_first: bool = field(default=True, metadata=dict(allow_override=False))
    # Gap between each measurement and its conditional pi pulse, in seconds. The
    # state bit is read just before the pi pulse, so this is the time the
    # measurement result has to reach the processor; the floor is
    # fproc_meas_clks + jump_fproc_clks = 72 clocks (144 ns) at the default
    # Qubic clock.
    fproc_delay: float = field(default=400e-9, metadata=dict(allow_override=False))
    # Gateware state-discrimination threshold for `channel`, in accumulator
    # units. The readout board reports state 1 when the accumulated I value is
    # below this; the Qubic backend writes it to the channel's threshold
    # register with every program containing this reset. None leaves the
    # register untouched.
    threshold: int | None = field(default=None, metadata=dict(allow_override=False))


def _structure_timeline(value) -> "Timeline":
    """Structures a timeline from its serialized form. Timelines are returned as is."""
    from qwip.sequencer.timeline import Timeline

    if isinstance(value, Timeline):
        return value

    return qwip.converter.structure(value, Timeline)


@register_operation
@qfrozen
class RepeatOperation(Operation):
    """Plays a timeline `n` times back to back.

    Equivalent to adding `body` to the parent timeline `n` times. The Qubic
    backend compiles it to a hardware loop if possible, so that the program size
    does not depend on `n`.

    Attributes:
        body: The timeline to repeat. Its `width` is the repetition period and
            must be set.
        n: The number of repetitions, a nonnegative integer or an expression.
        width: The total duration, `n * body.width`.
    """

    body: "qwip.sequencer.timeline.Timeline" = field(
        eq=id, converter=_structure_timeline, metadata=dict(allow_override=False)
    )
    n: NumberOrExpression = field(metadata=dict(allow_override=False))
    width: NumberOrExpression = field(init=False)

    @n.validator
    def _validate_n(self, attribute, value):
        if isinstance(value, Real) and (value < 0 or value != int(value)):
            raise ValueError(f"n must be a nonnegative integer, got {value}.")

    @width.default
    def _default_width(self):
        if self.body.width is None:
            raise ValueError("The body of a RepeatOperation needs a width.")
        return _to_python_number(self.n * self.body.width)

    @property
    def channels(self) -> set[str]:
        return set(self.body.channels)

    def resolve(self, **variable_map) -> Self:
        variable_map = {k: v for k, v in variable_map.items() if k in self.variables()}

        if not variable_map:
            return self

        body = self.body.copy().substitute(**variable_map)
        if body.constraints:
            body.substitute(**body.solve_constraints())

        n = self.n
        if isinstance(n, sym.Expr):
            n = _to_python_number(_variable_substitution(n, variable_map))

        return attrs.evolve(self, body=body, n=n)

    def assign_channels(self, **channels: str) -> Self:
        """Returns a copy with the channels of the body renamed.

        Args:
            **channels: A mapping of old channel names to new channel names.
        """
        return attrs.evolve(self, body=self.body.copy().assign_channels(**channels))


@qfrozen
class Waveform(Operation):
    def _update_fields(self, **kwargs) -> dict[str, Number]:
        fields = {}

        symbols = self.variables()

        for f in attrs.fields(type(self)):
            if not f.metadata.get("allow_override", True):
                continue

            value = getattr(self, f.name)
            match value:
                case sym.Expr():
                    subs = {
                        k: v
                        for k, v in kwargs.items()
                        if isinstance(v, (str, Real, sym.Expr))
                    }
                    fields[f.name] = value = _to_python_number(
                        _variable_substitution(value, subs)
                    )
                case str():
                    fields[f.name] = kwargs.get(value, kwargs.get(f.name, value))
                case _:
                    fields[f.name] = value

        return fields | {k: v for k, v in kwargs.items() if k not in symbols}

    def __call__(self, ts: np.ndarray, **kwargs) -> np.ndarray:
        kwargs = self._update_fields(**kwargs)

        try:
            wave = self.evaluate_timepoints(ts.astype(np.float32), **kwargs)
            return wave
        except TypeError as e:
            variables = set()
            for f in attrs.fields(type(self)):
                v = getattr(self, f.name)

                if not isinstance(v, Number) and f.name not in ("name", "channel"):
                    variables.add((f.name, v))

            text = (
                "The following string variables need to be resolved:\n\t"
                + "\n\t".join(f"{n} = {v}" for n, v in variables)
            )

            if variables:
                raise ValueError(text) from e
            else:
                raise e

    def __mul__(self, other) -> Self:
        return ConvolvedWaveform(a=self, b=other)

    def evaluate_timepoints(self, ts: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError(
            f"Method evaluate_timepoints not defined for {type(self)}!"
        )

    def plot(
        self,
        *,
        ts: np.ndarray | None = None,
        variables: dict[str, float] = {},
        ax: Axes | None = None,
        sample_rate: float | None = None,
        label: str = "",
        fig_kwargs: dict = {},
    ) -> Figure:
        wave = self.resolve(**variables)

        if wvars := wave.variables():
            raise ValueError(
                f"Cannot plot wave without concrete values for: {", ".join(wvars)}"
            )

        if ts is None:
            sample_rate = sample_rate or 101 / wave.width
            N = int(sample_rate * wave.width)
            ts = wave.t0 + np.r_[: N + 1] / sample_rate

        if ax is None:
            fig, ax = plt.subplots(**fig_kwargs)
        else:
            fig = ax.get_figure()

        w_t = wave(ts)
        ax.plot(ts, w_t.real)
        ax.plot(ts, w_t.imag)
        ax.xaxis.set_major_formatter(EngFormatter(unit="s"))

        return fig

    def fft(
        self, ts: np.ndarray, variables: dict[str, float] = {}
    ) -> tuple[np.ndarray, np.ndarray]:
        wave = self(ts, **variables)

        if len(wave.shape) > 1 and wave.shape[0] == 2:
            wave = 1j * wave[1] + wave[0]

        N = len(ts)
        fs = fft(wave)
        ks = fftfreq(N, ts[1] - ts[0])

        return fftshift(ks), fftshift(fs)


@register_operation
@qfrozen
class TimedWaveform(Waveform, TimedOperation):
    def evaluate_timepoints(
        self, ts: np.ndarray, width: float, t0: float, **kwargs
    ) -> np.ndarray:
        return np.zeros((len(self.channels), len(ts)))


@register_operation
@qfrozen
class Delay(TimedWaveform):
    hardware: bool = False


@register_operation
@qfrozen
class BasicWaveform(TimedWaveform):
    amplitude: NumberOrExpression = 1
    phase: NumberOrExpression = 0

    @property
    def complex_amp(self):
        return self.amplitude * sym.exp(1j * self.phase * sym.pi / 180)


@register_operation
@qfrozen
class InfiniteWaveform(BasicWaveform):
    width: NumberOrExpression = field(default=sym.oo, init=False)


@register_operation
@qfrozen
class Marker(TimedWaveform):
    width: NumberOrExpression = field(default=0, init=False)

    def plot(
        self,
        *,
        ts: np.ndarray | None = None,
        variables: dict[str, float] = {},
        ax: Axes | None = None,
        sample_rate: float | None = None,
        label: str = "",
        fig_kwargs: dict = {},
    ) -> Figure:
        wave = self.resolve(**variables)

        if not isinstance(wave.t0, Real):
            raise ValueError(f"Cannot plot Marker with t0 = {self.t0}")

        if ax is None:
            fig, ax = plt.subplots(**fig_kwargs)
        else:
            fig = ax.get_figure()

        label = label or f"{wave.name}"
        offset = ScaledTranslation(10 / 72, 0, fig.dpi_scale_trans)
        text_transform = ax.get_xaxis_transform() + offset

        ax.axvline(wave.t0)
        ax.text(wave.t0, 0.9, label, transform=text_transform)
        ax.autoscale_view()
        ax.xaxis.set_major_formatter(EngFormatter(unit="s"))

        return fig


@qfrozen
class ConvolvedWaveform(Waveform):
    a: Waveform
    b: Waveform = field()

    @b.validator
    def _validate_operands(self, attribute, value):
        a = self.a
        b = value
        if a.channel and b.channel and a.channel != b.channel:
            raise ValueError(
                f"Cannot convolve waveforms on different channels. Got channels "
                f"'{a.channel}' != '{b.channel}'"
            )

    @property
    def width(self) -> NumberOrExpression:
        return self.a.width + self.b.width

    @property
    def t0(self) -> NumberOrExpression:
        return self.a.t0 + self.b.t0

    @property
    def phase(self) -> NumberOrExpression:
        return self.a.phase + self.b.phase

    @property
    def channel(self) -> str:
        return self.a.channel or self.b.channel

    def evaluate_timepoints(self, ts: np.ndarray, **kwargs) -> np.ndarray:
        t0 = kwargs.get("t0", self.t0)

        start = ts[0]
        (N,) = ts.shape

        t0 = ((t0 - start) / 2).astype(np.float32)

        t_eval = ts - start
        t_eval = np.r_[-t_eval[::-1], t_eval[1:]]

        a_t = self.a(t_eval, **(kwargs | dict(t0=t0)))
        b_t = self.b(t_eval, **(kwargs | dict(t0=t0)))

        w_t = convolve(a_t, b_t, mode="full")

        return w_t[2 * (N - 1) : 3 * (N - 1) + 1]

    def assign_channel(self, new_channel, /) -> Self:
        """Returns a modified waveform with a new channel."""
        return self.evolve(a_channel=new_channel, b_channel=new_channel)


@register_operation
@qfrozen
class TriggeredWaveform(BasicWaveform):
    target: "qwip.sequencer.timeline.Timeline | None" = field(
        default=None, eq=id, metadata=dict(allow_override=False)
    )

    def evaluate_timepoints(
        self, ts: np.ndarray, width: float, amplitude: float, t0: float, **kwargs
    ) -> np.ndarray:
        ts = ts - t0
        wave = ((ts > 0) & (ts < width)).astype(np.int8)

        return wave


@register_operation
@qfrozen
class ReadoutMarker(Marker): ...


@register_operation
@qfrozen
class DCWaveform(InfiniteWaveform):
    def evaluate_timepoints(
        self, ts: np.ndarray, amplitude: float, phase: float, t0: float, **kwargs
    ) -> np.ndarray:
        rphi = amplitude * np.exp(1j * phase * np.pi / 180)
        wave = rphi * np.ones_like(ts, dtype=np.complex64)
        return wave

    def plot(
        self,
        *,
        ts: np.ndarray | None = None,
        variables: dict[str, float] = {},
        ax: Axes | None = None,
        sample_rate: float | None = None,
        label: str = "",
        fig_kwargs: dict = {},
    ) -> Figure:
        wave = self.resolve(**variables)

        if not isinstance(wave.amplitude, Real):
            raise ValueError(
                f"Cannot plot DCWaveform with amplitude = {self.ampllitude}"
            )

        if ax is None:
            fig, ax = plt.subplots(**fig_kwargs)
        else:
            fig = ax.get_figure()

        ax.axhline(wave.t0)
        ax.autoscale_view()
        ax.xaxis.set_major_formatter(EngFormatter(unit="s"))

        return fig


@register_operation
@qfrozen
class CWWaveform(InfiniteWaveform):
    frequency: Frame
    phase: NumberOrExpression = 0
    # offset: NumberOrExpression = field(
    #     default=0, converter=lambda v: float(v) if isinstance(v, int) else v
    # )
    frame: Frame | None = None
    hardware_modulation: bool = False

    @dynamic_default(phase_unit="units/phase")
    def evaluate_timepoints(
        self,
        ts: np.ndarray,
        amplitude: float,
        phase: float,
        phase_tracker: PhaseTracker | None = None,
        frames: dict[str, Frame] = {},
        phase_unit: str = None,
        **kwargs,
    ) -> np.ndarray:
        """Single frequency waveform.

        A CW waveform creates a single frequency valued waveform with infinite
        support. If a phase tracker is supplied, the relevant phases will also
        be adjusted when computing timepoints.

        Args:
            ts: Time values at which to evaluate the pulse.
            amplitude: The amplitude of the modulation tone.
            phase: The starting phase of the modulation tone.
            phase_tracker: A phase tracking dictionary mapping modulation channels
                to a ndarray of times and discrete phase jumps.
            phase_unit: Either degrees or radians, specifies the phase units.
                Defaults to the value set in `qsettings['units/phase']`.

        Returns:
            A ndarray containing the function w(t) evaluated at the specified
            times.
        """
        if phase_tracker:
            # phase tracking frame and drive frequency are different and neither is None
            if len({self.frequency, self.frame, None}) == 3:
                df = self.frequency - self.frame
            else:
                df = Frame()

            frame = self.frame or self.frequency
            phis = phase_tracker.compute_integrated_phase(frame, ts)
            software_oscillator = phase_tracker.compute_oscillator_phase(
                frame, ts, frames, df
            )
        else:
            phis = np.zeros_like(ts)
            freq = 2 * np.pi * self.frequency.resolve(**frames).offset
            software_oscillator = freq * ts

        if phase_unit.lower() == "degrees":
            phase *= np.pi / 180
            phis *= np.pi / 180

        # Add base modulation at the relevant frequency if doing software modulation
        oscillator = 0 if self.hardware_modulation else software_oscillator
        amplitude = 1 if self.hardware_modulation else amplitude
        phase = 0 if self.hardware_modulation else phase
        wave = amplitude * np.exp(1j * (oscillator + phis + phase), dtype=np.complex64)

        return wave


@register_operation
@qfrozen
class ModulatedWaveform(Waveform):
    envelope: Waveform
    modulation: CWWaveform

    @property
    def width(self) -> NumberOrExpression:
        return self.envelope.width

    @property
    def t0(self) -> NumberOrExpression:
        return self.envelope.t0

    @property
    def amplitude(self) -> NumberOrExpression:
        A_e = self.envelope.amplitude
        A_m = self.modulation.amplitude

        return A_e * A_m

    @property
    def phase(self) -> NumberOrExpression:
        phi_e = self.envelope.phase
        phi_m = self.modulation.phase

        return phi_e + phi_m

    @property
    def channel(self) -> str:
        return self.modulation.channel

    def evaluate_timepoints(
        self, ts: np.ndarray, complex_out: bool = False, **kwargs
    ) -> np.ndarray:
        modulation = self.modulation(ts, **kwargs)
        envelope = self.envelope(ts, **kwargs)

        wave = envelope * modulation

        return wave

    def update_phase_tracker(
        self,
        time: float,
        phase_tracker: PhaseTracker,
        frames: dict[str, Frame] = {},
    ) -> None:
        modulation = self.modulation
        if len({modulation.frequency, modulation.frame, None}) == 3:
            df = (modulation.frequency - modulation.frame).resolve(**frames).offset
            tau = self.width.offset

            phi = df * tau * 360
            t0 = time + tau
            phis = modulation.frame.distribute_phase(phi)

            for frame, phase in phis.items():
                phase_tracker.append(frame, PhaseJump(t0, phase))

    def assign_channel(self, new_channel, /) -> Self:
        """Returns a modified waveform with a new channel."""
        return self.evolve(modulation_channel=new_channel)


@register_operation
@qfrozen
class VirtualZWaveform(Marker):
    """A Virtual-Z operation.

    Virtual-Z gates are implemented by applying a phase update to a particular reference
    frame that tracks the qubit phase evolution.
    """

    frame: Frame
    phase: NumberOrExpression = 0

    def update_phase_tracker(
        self,
        time: float,
        phase_tracker: PhaseTracker,
        frames: dict[str, Frame] = {},
    ) -> None:
        phase_tracker.append(self.frame, PhaseJump(time, self.phase))

    def plot(
        self,
        *,
        ts: np.ndarray | None = None,
        variables: dict[str, float] = {},
        ax: Axes | None = None,
        sample_rate: float | None = None,
        label: str = "",
        fig_kwargs: dict = {},
    ) -> Figure:
        return super().plot(
            ts=ts,
            variables=variables,
            ax=ax,
            sample_rate=sample_rate,
            label=label or f"VZ[{self.frame}, {self.phase}]",
            fig_kwargs=fig_kwargs,
        )


@register_operation
@qfrozen
class PhaseResetWaveform(Marker):
    frame: Frame

    def update_phase_tracker(
        self, time, phase_tracker: PhaseTracker, frames: dict[str, Frame] = {}
    ) -> None:
        phase_tracker.reset(self.frame, time)


@register_operation
@qfrozen
class SquareWaveform(BasicWaveform):
    def evaluate_timepoints(
        self,
        ts: np.ndarray,
        width: float,
        amplitude: float,
        phase: float,
        t0: float,
        **kwargs,
    ) -> np.ndarray:
        """Square waveform.

        Args:
            ts: Time values at which to evaluate the pulse.
            width: The width of the square pulse.
            amplitude: The amplitude of the pulse.
            phase: The phase of the pulse.
            t0: The starting time of the pulse.

        Returns:
            A ndarray containing the function w(t) evaluated at the specified
            times.
        """
        ts = ts - t0
        rphi = amplitude * np.exp(1j * phase * np.pi / 180)
        wave = rphi * ((ts > 0) & (ts < width)).astype(np.complex64)

        return wave


@register_operation
@qfrozen
class GaussianWaveform(BasicWaveform):
    cutoff: NumberOrExpression = 3

    def evaluate_timepoints(
        self,
        ts: np.ndarray,
        width: float,
        amplitude: float,
        phase: float,
        t0: float,
        cutoff: float,
        **kwargs,
    ) -> np.ndarray:
        """Gaussian waveform.

        Args:
            ts: Time values at which to evaluate the pulse.
            width: The width of the Gaussian pulse, the Gaussian waveform will be
                truncated such that w(t) == 0 for t < t0 and t > t0 + width.
            amplitude: The amplitude of the pulse.
            phase: The phase of the pulse.
            t0: The starting time of the pulse.
            cutoff: How many standard deviations to include in the pulse width.
                This defines the standard deviation as sigma = width / (2 * cutoff).

        Returns:
            A ndarray containing the function w(t) evaluated at the specified
            times.
        """
        ts = ts - t0
        sigma = width / (2 * cutoff)
        rphi = amplitude * np.exp(1j * phase * np.pi / 180)
        wave = rphi * np.exp(
            -0.5 * (ts - width / 2) ** 2 / sigma**2, dtype=np.complex64
        )

        wave[~((0 <= ts) & (ts <= width))] = 0

        return wave


@register_operation
@qfrozen
class CosineRampWaveform(BasicWaveform):
    ramp: NumberOrExpression | None = None
    ramp_fraction: NumberOrExpression | None = field(
        default=0.1, validator=[validators.le(0.5), validators.gt(0)]
    )

    def evaluate_timepoints(
        self,
        ts: np.ndarray,
        width: float,
        amplitude: float,
        phase: float,
        t0: float,
        ramp: float = None,
        ramp_fraction: float = 0.1,
        **kwargs,
    ) -> np.ndarray:
        """Square pulse with cosine ramps.

        Args:
            ts: Time values at which to evaluate the pulse.
            width: The total width of the cosine ramp pulse, including ramp times.
            amplitude: The amplitude of the pulse.
            phase: The phase of the pulse.
            t0: The starting time of the pulse.
            ramp: The ramp fraction. The pulse will be smoothly varied from 0 to
                amplitude and vice versa over a time (width * ramp) at the
                beginning and end of the pulse.

        Returns:
            A ndarray containing the function w(t) evaluated at the specified
            times.
        """
        ts = ts - t0
        if ramp is not None:
            rlen = min(ramp, 0.5 * width)
        elif ramp_fraction is not None:
            rlen = ramp_fraction * width
        else:
            raise ValueError("One of ramp or ramp_fraction must be specified!")

        wave = np.zeros_like(ts, dtype=np.complex64)

        rphi = amplitude * np.exp(1j * phase * np.pi / 180)

        ramp_up = (0 <= ts) & (ts < rlen)
        wave[ramp_up] = 0.5 * rphi * (1 - np.cos(np.pi / rlen * ts[ramp_up]))

        const = (rlen <= ts) & (ts < width - rlen)
        wave[const] = rphi

        ramp_down = (width - rlen <= ts) & (ts < width)
        wave[ramp_down] = (
            0.5 * rphi * (1 + np.cos(np.pi / rlen * (ts[ramp_down] - width + rlen)))
        )

        return wave


@lru_cache(maxsize=512)
def _integrated_slepian_trajectory(
    sample_count: int,
    time_bandwidth: float,
    rounding_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a normalized, rounded, integrated second-DPSS trajectory."""
    minimum_count = int(np.floor(2 * time_bandwidth)) + 2
    sample_count = max(int(sample_count), minimum_count, 3)

    x = np.linspace(0.0, 1.0, sample_count)
    derivative = dpss(
        sample_count,
        time_bandwidth,
        Kmax=2,
        sym=True,
        norm=2,
    )[1]

    # Trapezoidal integration without importing another SciPy namespace.
    dx = np.diff(x)
    trajectory = np.empty(sample_count, dtype=float)
    trajectory[0] = 0.0
    trajectory[1:] = np.cumsum(0.5 * (derivative[:-1] + derivative[1:]) * dx)

    # The k=1 DPSS is antisymmetric in exact arithmetic. Remove the small
    # numerical endpoint drift before normalizing the out-and-back excursion.
    trajectory -= x * trajectory[-1]
    if trajectory[sample_count // 2] < 0:
        trajectory *= -1

    if rounding_fraction > 0:
        rounding_fraction = min(float(rounding_fraction), 0.5)
        edge = np.ones_like(x)
        rising = x < rounding_fraction
        falling = x > 1 - rounding_fraction
        edge[rising] = 0.5 * (
            1 - np.cos(np.pi * x[rising] / rounding_fraction)
        )
        edge[falling] = 0.5 * (
            1 - np.cos(np.pi * (1 - x[falling]) / rounding_fraction)
        )
        trajectory *= edge

    trajectory[[0, -1]] = 0.0
    peak = np.max(np.abs(trajectory))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Could not normalize the integrated Slepian trajectory.")

    trajectory /= peak
    return x, trajectory


@register_operation
@qfrozen
class IntegratedSlepianWaveform(BasicWaveform):
    """Rounded, integrated second-DPSS waveform for an out-and-back excursion.

    The antisymmetric order-one DPSS is interpreted as the derivative of the
    control trajectory. Integrating it produces a symmetric excursion from
    zero to ``amplitude`` and back to zero. ``rounding`` applies an additional
    cosine taper to the start and end of that trajectory so the physical
    envelope has exact zero endpoints and reduced sensitivity to finite control
    bandwidth.

    This class generates a normalized control envelope. Mapping that envelope
    through a device-specific frequency-versus-flux curve and applying line
    predistortion remain calibration-layer responsibilities.
    """

    time_bandwidth: NumberOrExpression = 2.3
    rounding: NumberOrExpression = 0

    def evaluate_timepoints(
        self,
        ts: np.ndarray,
        width: float,
        amplitude: float,
        phase: float,
        t0: float,
        time_bandwidth: float,
        rounding: float,
        **kwargs,
    ) -> np.ndarray:
        if width <= 0:
            raise ValueError("IntegratedSlepianWaveform width must be positive.")
        if time_bandwidth <= 0:
            raise ValueError("time_bandwidth must be positive.")
        if rounding < 0:
            raise ValueError("rounding must be non-negative.")

        local_ts = np.asarray(ts, dtype=float) - t0
        wave = np.zeros_like(local_ts, dtype=np.complex64)
        inside = (0 <= local_ts) & (local_ts <= width)
        if not np.any(inside):
            return wave

        if len(local_ts) > 1:
            positive_steps = np.diff(local_ts)
            positive_steps = positive_steps[positive_steps > 0]
            dt = float(np.median(positive_steps)) if len(positive_steps) else width
        else:
            dt = width

        sample_count = int(np.ceil(width / dt)) + 1
        rounding_fraction = min(float(rounding) / width, 0.5)
        x, trajectory = _integrated_slepian_trajectory(
            sample_count,
            float(time_bandwidth),
            rounding_fraction,
        )

        normalized_time = np.clip(local_ts[inside] / width, 0.0, 1.0)
        envelope = np.interp(normalized_time, x, trajectory)
        complex_amplitude = amplitude * np.exp(1j * phase * np.pi / 180)
        wave[inside] = complex_amplitude * envelope

        return wave


@register_operation
@qfrozen
class DRAG(Waveform):
    envelope: Waveform
    lmbda: NumberOrExpression = 0
    lmbda2: NumberOrExpression = 0

    @property
    def width(self) -> NumberOrExpression:
        return self.envelope.width

    @property
    def t0(self) -> NumberOrExpression:
        return self.envelope.t0

    @property
    def amplitude(self) -> NumberOrExpression:
        self.envelope.amplitude

    @property
    def phase(self) -> NumberOrExpression:
        return self.envelope.phase

    @property
    def channel(self) -> str:
        return self.envelope.channel

    def evaluate_timepoints(
        self, ts: np.ndarray, lmbda: float, lmbda2: float, **kwargs: Any
    ) -> np.ndarray:
        """Numerical DRAG pulse.

        Args:
            ts: Time values at which to evaluate the pulse.
            lmbda: The DRAG parameter used to control the amplitude of the
                quadrature correction.
            **kwargs: All keyword arguments are passed to the envelope function.

        Returns:
            A ndarray containing the function w(t) evaluated at the specified
            times.
        """
        envelope = self.envelope(ts, **kwargs)

        d1 = np.gradient(envelope, ts)
        d2 = np.gradient(d1, ts)

        return envelope + 1j * lmbda * d1 + lmbda2 * d2

    def assign_channel(self, new_channel, /) -> Self:
        """Returns a modified waveform with a new channel."""
        return self.evolve(envelope_channel=new_channel)


# ========== Waveform converters ========== #


def make_operation_structure_fn(cls):
    structure_attrs = make_attrs_structure_fn(cls)

    def structure_fn(val, cls):
        if isinstance(val, cls):
            return val

        subclass = REGISTERED_OPERATIONS.get(
            val.get("__class__"),
        )

        if subclass is None:
            logger.warning(
                f"No registered operation found. Structuring {val} as {cls}."
            )
            return structure_attrs(val, cls)

        if subclass is VirtualZWaveform and "mod_key" in val:
            logger.warning(
                "VirtualZWavefrom 'mod_key' has been renamed to 'frame' and is now "
                "deprecated. Update all unstructured waveforms accordingly."
            )
            val["frame"] = val["mod_key"]
            del val["mod_key"]

        if "channels" in val:
            logger.warning(
                "Waveform 'channels' has been renamed to 'channel' and is now "
                "deprecated. Waveforms can only have a single string channel now."
            )
            val["channel"] = "".join(sorted(val["channels"]))
            del val["channels"]

        return qwip.converter.structure(val, subclass)

    return structure_fn


def make_operation_unstructure_fn(cls):
    unstructure_attrs = make_attrs_unstructure_fn(cls)

    def unstructure_fn(obj):
        return {**unstructure_attrs(obj), "__class__": type(obj).__name__}

    return unstructure_fn


qwip.converter.register_structure_hook_factory(
    lambda cls: cls in (BasicWaveform, Waveform, Operation), make_operation_structure_fn
)

qwip.converter.register_unstructure_hook_factory(
    lambda cls: issubclass(cls, Operation), make_operation_unstructure_fn
)

qwip.converter.register_structure_hook(
    NumberOrExpression,
    lambda v, cls: _to_python_number(qwip.converter.structure(v, sym.Expr)),
)

__all__ = [
    "register_operation",
    "Operation",
    "Waveform",
    "BasicWaveform",
    "BranchOperation",
    "ResetOperation",
    "RepeatOperation",
    "ConvolvedWaveform",
    "InfiniteWaveform",
    "Marker",
    "TriggeredWaveform",
    "ReadoutMarker",
    "DCWaveform",
    "CWWaveform",
    "ModulatedWaveform",
    "VirtualZWaveform",
    "SquareWaveform",
    "GaussianWaveform",
    "CosineRampWaveform",
    "IntegratedSlepianWaveform",
    "PhaseResetWaveform",
    "DRAG",
]
