"""The argument checks every sensor pipeline shares, each step running them before its work.

A step refuses what it cannot use before it reads a sample: a setting of the
wrong type or out of range, a keyword its library does not take, a range whose
bounds are reversed, or an array that does not line up with the times. Each
refusal names the argument, the value and what is allowed, instead of leaving
pandas, NumPy, scikit-digital-health or NeuroKit2 to fail deep inside the work,
or to read the setting in some other way without a word. Each step's own
``check_settings`` says which setting takes which rule; the rules are written
here once, for the accelerometer, the skin conductance and the pulse alike, so
that the same setting gets the same refusal from every step it is passed to.
"""

import inspect
import math
import numbers
import typing as t

import numpy as np


def _shape(values) -> tuple | str:
    """An array's shape, or ``"ragged"`` for a sequence whose rows differ in length."""
    try:
        return np.shape(values)
    except ValueError:
        return "ragged"


def check_one_per_sample(n_samples: int, *, accel=None, **channels) -> None:
    """Refuse an array that does not hold one row per sample.

    Parameters
    ----------
    n_samples : int
        The number of samples, the length of ``time``.
    accel : array-like, optional
        Must have shape ``(n_samples, 3)``: one row per sample, one column per
        axis.
    **channels : array-like or None
        Each must hold ``n_samples`` values in one dimension; ``None`` (a channel
        not given) is skipped. The keyword is the name the message uses.

    Raises
    ------
    ValueError
        If ``accel`` or a channel does not have that shape. The message names
        the array, its shape and the number of samples.
    """
    if accel is not None:
        shape = _shape(accel)
        if shape != (n_samples, 3):
            raise ValueError(
                f"accel must have shape (N, 3), one row per sample of time and one column per "
                f"axis; got shape {shape} for {n_samples} samples"
            )
    for name, values in channels.items():
        if values is None:
            continue
        shape = _shape(values)
        if shape != (n_samples,):
            raise ValueError(
                f"{name} must hold one value per sample of time; got shape {shape} for "
                f"{n_samples} samples"
            )


def as_number(name: str, value) -> float:
    """``value`` as a ``float``; a ``TypeError`` naming ``name`` for anything not a number.

    ``True`` and ``False`` are refused too: a flag passed where a number belongs
    is a mistake, not a 1 or a 0. ``NaN`` and the infinities pass: what range a
    number must lie in is the caller's rule (:func:`check_number`).

    Raises
    ------
    TypeError
        If ``value`` is not a real number.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def check_number(
    name: str,
    value,
    *,
    above: float | None = None,
    at_least: float | None = None,
    at_most: float | None = None,
    whole: bool = False,
    infinite: bool = False,
) -> float:
    """Refuse a setting that is not a number in its range; return it as a ``float``.

    Parameters
    ----------
    name : str
        The setting's name, as the message gives it.
    value : object
        The setting's value. ``True`` and ``False`` are not numbers here.
    above, at_least, at_most : float, optional
        The range: strictly above ``above``, at least ``at_least``, at most
        ``at_most``.
    whole : bool, default False
        The number must be a whole number, such as a count.
    infinite : bool, default False
        Positive infinity is allowed, as "no bound". ``NaN`` never is.

    Returns
    -------
    float
        ``value``, as a ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a number (:func:`as_number`).
    ValueError
        If it is ``NaN``, infinite where that is not allowed, not whole where
        it must be, or outside the range.
    """
    number = as_number(name, value)
    finite = math.isfinite(number)
    if math.isnan(number) or (not finite and not (infinite and number > 0)):
        allowed = "a finite number or infinity" if infinite else "a finite number"
        raise ValueError(f"{name} must be {allowed}, got {value!r}")
    if whole and finite and not number.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if above is not None and not number > above:
        raise ValueError(f"{name} must be above {above:g}, got {value!r}")
    if at_least is not None and not number >= at_least:
        raise ValueError(f"{name} must be {at_least:g} or more, got {value!r}")
    if at_most is not None and not number <= at_most:
        raise ValueError(f"{name} must be {at_most:g} or less, got {value!r}")
    return number


def check_share(name: str, value) -> float:
    """Refuse a setting that is not a share from 0 to 1; return it as a ``float``.

    The one definition of a share, used by every setting that is one: the
    sensors' (the part of an epoch that must hold a temperature, say) and the
    wear thresholds (``tables.epochs.check_min_valid_fraction``). A share is a
    number from 0 to 1, both included, and is refused in those words: above 1
    nothing could reach it, and below 0 everything would, an epoch with no
    data included. ``NaN`` is refused too.

    A value is a number when ``float()`` reads it, so a NumPy number, a NumPy
    array of one value, a ``decimal.Decimal`` and a ``fractions.Fraction``
    pass. Text is refused, even text ``float()`` would read (``"0.5"``, as
    ``str``, ``bytes``, ``bytearray`` or a NumPy array of text): a setting is
    given as a number. So are ``True`` and ``False``, as Python's, NumPy's or
    held in a NumPy array, which ``float()`` would read as 1 and 0: a flag
    passed where a share belongs is a mistake, not a share.

    Parameters
    ----------
    name : str
        The setting's name, as the message gives it.
    value : object
        The setting's value.

    Returns
    -------
    float
        ``value``, as a ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a number (text, ``None``, ``pandas.NA``), or is a
        flag. The message names the setting, the value and its type.
    ValueError
        If it is below 0, above 1 or ``NaN``. The message names the setting and
        the value.

    Examples
    --------
    >>> import decimal
    >>> import numpy as np
    >>> check_share("min_eda_coverage", decimal.Decimal("0.5")), check_share("min_eda_coverage", np.array(0.25))
    (0.5, 0.25)
    """
    inner = value.item() if isinstance(value, np.ndarray) and value.size == 1 else value
    number = None
    if not isinstance(inner, (bool, np.bool_, str, bytes, bytearray)):
        try:
            number = float(inner)
        except (TypeError, ValueError):
            pass
    if number is None:
        raise TypeError(f"{name} must be a share, got {value!r} ({type(value).__name__}): give a number from 0 to 1")
    # `not 0 <= x <= 1` rather than `x < 0 or x > 1`, so NaN is refused too.
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a share from 0 to 1, got {number!r}")
    return number


def check_ordered_pair(
    name: str, value, *, unit: str, lowest_above: float | None = None, why: str = ""
) -> tuple[float, float]:
    """Refuse a range that is not two finite numbers, the lower below the upper; return the two.

    A reversed range keeps no value at all, whatever the signal, and an infinite
    bound lets an infinite sample through.

    Parameters
    ----------
    name : str
        The setting's name, as the message gives it.
    value : sequence of two numbers
        The range, ``(lowest, highest)``.
    unit : str
        The bounds' unit, as the message gives it, such as ``"°C"``.
    lowest_above : float, optional
        The lower bound must also lie strictly above this.
    why : str, optional
        What a range that breaks the rule would do, added to the message.

    Returns
    -------
    tuple of (float, float)
        The two bounds, as floats.

    Raises
    ------
    TypeError
        If ``value`` is not a sequence, or a bound is not a number.
    ValueError
        If ``value`` does not hold two bounds, or they are not finite, not in
        order, or the lower is not above ``lowest_above``.
    """
    two = f"{name} must be two numbers, the lower and the upper bound, got {value!r}"
    try:
        bounds = list(value)
    except TypeError:
        raise TypeError(two) from None
    if len(bounds) != 2:
        raise ValueError(two)
    lower, upper = (as_number(name, bound) for bound in bounds)
    order = "the lower" + ("" if lowest_above is None else f" above {lowest_above:g} and") + " below the upper"
    if not (
        math.isfinite(lower) and math.isfinite(upper) and lower < upper
        and (lowest_above is None or lower > lowest_above)
    ):
        raise ValueError(
            f"{name} must be two finite numbers in {unit}, {order}, got {value!r}" + (f": {why}" if why else "")
        )
    return lower, upper


def check_rate(fs, *, above: float = 0.0, why: str = "") -> float:
    """Refuse a sampling rate ``fs`` that is not a finite number above ``above`` Hz; return it.

    ``why`` is added to the message after the bound, so the error says what
    the bound protects.

    Raises
    ------
    TypeError
        If ``fs`` is not a number.
    ValueError
        If it is not finite, or not above ``above``.
    """
    value = as_number("fs", fs)
    if math.isfinite(value) and value > above:
        return value
    if above == 0.0:
        raise ValueError(f"fs must be positive and finite, got {fs!r}")
    raise ValueError(f"fs must be above {above:g} Hz{why}, got {fs!r}")


def check_flag(name: str, value) -> None:
    """Refuse a setting that is not ``True`` or ``False``.

    Raises
    ------
    TypeError
        If ``value`` is not a bool.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be True or False, got {value!r}")


def check_keywords(
    name: str, keywords, accepted: t.Callable, *, reserved: t.Iterable[str] = ()
) -> None:
    """Refuse keywords that a library's class or function does not take.

    Parameters
    ----------
    name : str
        The setting that holds the keywords, as the message gives it, such as
        ``"sleep_kwargs"``.
    keywords : dict or None
        The keywords, by name; ``None`` is none.
    accepted : callable
        The library's class or function they are passed to; the names it takes
        are read from its signature.
    reserved : iterable of str, optional
        Names the step sets itself, which the keywords may not hold.

    Raises
    ------
    TypeError
        If ``keywords`` is not a dict, or holds a reserved name or a name
        ``accepted`` does not take (any name, where it takes ``**kwargs``).
        The message lists the names it takes.
    """
    if keywords is None:
        return
    if not isinstance(keywords, dict):
        raise TypeError(f"{name} must be a dict of settings by name, got {keywords!r}")
    reserved = tuple(reserved)
    parameters = inspect.signature(accepted).parameters.values()
    taken = [
        p.name
        for p in parameters
        if p.name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    held = sorted(k for k in keywords if k in reserved)
    if held:
        raise TypeError(f"{name} must not hold {held}: this step sets them itself")
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return  # it takes any name
    unknown = sorted(k for k in keywords if k not in taken)
    if unknown:
        allowed = [k for k in taken if k not in reserved]
        raise TypeError(
            f"{name} holds {unknown}, which {accepted.__module__}.{accepted.__qualname__} "
            f"does not take; it takes {allowed}"
        )
