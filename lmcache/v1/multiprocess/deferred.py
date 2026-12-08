# SPDX-License-Identifier: Apache-2.0
"""A request handler's answer that may come after the handler returned."""

# Standard
from typing import Any, Callable, TypeVar, get_args, get_origin

# First Party
from lmcache.v1.transport.futures import MessagingFuture

T = TypeVar("T")
U = TypeVar("U")


def unwrap_deferred_type(annotation: Any) -> Any:
    """Return T for Deferred[T], and any other annotation as is."""
    if get_origin(annotation) is Deferred:
        return get_args(annotation)[0]
    return annotation


class Deferred(MessagingFuture[T]):
    """A handler's answer that may be set after the handler returned.

    The reply is sent when it is set; the handler's thread is free as soon
    as the handler returns. Annotate the handler -> Deferred[T]: T is the
    wire type. Only client-affinity handlers may return one. The handler's
    code sets it, from any thread, once.
    """

    @classmethod
    def completed(cls, result: T) -> "Deferred[T]":
        """Return a Deferred that already holds result."""
        deferred: Deferred[T] = cls()
        deferred.set_result(result)
        return deferred

    def then(self, convert: Callable[[T], U]) -> "Deferred[U]":
        """Return a Deferred of convert(answer).

        It is answered when this one is, on the thread that answers it, or
        at once if it already is. An error of this one, or of convert, is
        its error.

        Args:
            convert: Maps this Deferred's answer.
        """
        converted: Deferred[U] = Deferred()

        def complete(done: MessagingFuture[T]) -> None:
            try:
                converted.set_result(convert(done.result()))
            except BaseException as error:
                converted.set_exception(error)

        self.add_done_callback(complete)
        return converted
