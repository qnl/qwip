import typing
from collections.abc import Callable, Iterable, Mapping
from functools import singledispatch, update_wrapper
from inspect import isclass
from types import UnionType
from typing import Annotated, Any, ForwardRef, Self, TypeAliasType, Union

import numpy as np
from loguru import logger
from numpy.typing import NDArray as _NDArray


def expand_type_alias(tp: Any) -> Any:
    """Replaces a `type` statement alias with the type it refers to.

    Args:
        tp: A type, which may be an alias or a parametrized alias.

    Returns:
        The aliased type with any type arguments substituted, or `tp` if it is
        not an alias.
    """
    while True:
        if isinstance(tp, TypeAliasType):
            tp = tp.__value__
        elif isinstance(orig := typing.get_origin(tp), TypeAliasType):
            tp = orig.__value__[typing.get_args(tp)]
        else:
            return tp


def get_origin(tp: Any) -> Any:
    """Equivalent to `typing.get_origin`, but expands type aliases first."""
    return typing.get_origin(expand_type_alias(tp))


def get_args(tp: Any) -> tuple[Any, ...]:
    """Equivalent to `typing.get_args`, but expands type aliases first."""
    return typing.get_args(expand_type_alias(tp))


# numpy.typing.NDArray is a type alias in numpy >= 2.5, and Annotated can only
# be parametrized if the alias is expanded.
NDArray = Annotated[expand_type_alias(_NDArray), ""]


def issubtype(tp, cls):
    orig_tp = get_origin(tp)
    return (isclass(tp) or isclass(orig_tp)) and issubclass(orig_tp or tp, cls)


def is_annotated_type(tp):
    return get_origin(tp) is Annotated


def is_callable_type(tp):
    if o := get_origin(tp):
        return issubtype(o, Callable)
    else:
        return issubtype(tp, Callable)


def is_union_type(tp):
    return get_origin(tp) in {Union, UnionType}


def is_optional_type(tp, arg_tp=None):
    args = get_args(tp)
    is_opt = is_union_type(tp) and type(None) in args

    if arg_tp is None:
        return is_opt
    else:
        return is_opt and all(issubtype(a, arg_tp) for a in args if a is not None)


def is_generic_type(tp, origin_tp=None):
    if origin_tp is None:
        return get_origin(tp) is not None

    if o := get_origin(tp):
        return issubtype(o, origin_tp)
    else:
        return issubtype(tp, origin_tp)


def is_iterable_type(tp):
    return is_generic_type(tp, Iterable)


def is_mapping_type(tp):
    return is_generic_type(tp, Mapping)


def is_ndarray_type(tp):
    return is_generic_type(tp, np.ndarray)


def generic_to_string(tp: type) -> str:
    """Returns a string representation of generic types without the full module path.

    By default, `str(type)` will use the full path of a module when representing user
    defined types, while `type.__name__` will only return the generic type without any
    arguments.

    Args:
        tp: A python class/type.

    Returns:
        The string representation of the type without full module path qualifiers.
    """
    args = get_args(tp)
    if args:
        return tp.__name__ + f"[{', '.join(generic_to_string(a) for a in args)}]"

    return tp.__name__


def replace_self_type(tp: type[Self], cls: type) -> type:
    """Replaces instances of Self type with a class ForwardRef

    This function recursively iterations through any arguments of the given
    type and replaces any instances of Self with a forward references with
    the class module specified.

    Args:
        tp: A type to replace instances of Self
        cls: The cls tp replace Self with

    Returns:
        A forward reference that references the class.
    """
    if tp is Self:
        return ForwardRef(cls.__name__, module=cls.__module__, is_class=True)

    if isinstance(tp, (str, ForwardRef)):
        return tp

    args = get_args(tp)
    orig = get_origin(tp)

    if orig:
        orig = replace_self_type(orig, cls)
        args = tuple(replace_self_type(a, cls) for a in args)

        if orig is UnionType:
            orig = Union

        return orig[args]  # type: ignore

    return tp


def typedispatch(func):
    """Type-dispatch generic function decorator.

    This function modifies the singledispatch function from the functools module
    to allow for single dispatch converters based on types. This allows converters
    to be defined for different attributes when attrs classes are being created.
    """

    _dispatcher = singledispatch(func)
    # _dispatcher.registry is a read-only MappingProxy
    registry = {}

    def dispatch(tp: type) -> Callable:
        if origin := get_origin(tp):
            tp = origin

        try:
            impl = registry[tp]
        except KeyError:
            impl = _dispatcher.dispatch(tp) if isinstance(tp, type) else func

        return impl

    def register(tp: type, func: Callable | None = None) -> Callable:
        if func is None:
            return lambda f: register(tp, f)

        if origin := get_origin(tp):
            tp = origin

        # functools singledispatch can handle normal classes
        if not isinstance(tp, type):
            registry[tp] = func
        else:
            _dispatcher.register(tp, func)

        return func

    def wrapper(*args, **kwargs):
        if not args:
            raise TypeError(f"{funcname} requires at least 1 positional argument")
        return dispatch(args[0])(*args, **kwargs)

    funcname = getattr(func, "__name__", "typedispatch function")
    wrapper.register = register
    wrapper.dispatch = dispatch
    wrapper.registry = registry
    wrapper._dispatcher = _dispatcher
    update_wrapper(wrapper, func)
    return wrapper
