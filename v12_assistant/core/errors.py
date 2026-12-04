"""The exceptions the whole add-on raises and catches.

ToolError: a tool can't do what was asked (shown to the user as the result).
ServiceError: a network call failed. StepBlocked: a step can't be planned.
_NoFit: the chosen tool turns the step down, so it is routed again.
"""


class ToolError(Exception):
    """Raised by tools for expected, user-readable failures."""


class ServiceError(Exception):
    """A user-readable problem talking to Ollama or Jev; aborts the whole plan."""

    def __init__(self, msg="", code=None):
        super().__init__(msg)
        self.code = code


class StepBlocked(Exception):
    def __init__(self, msg="", step_args=None):
        super().__init__(msg)
        self.step_args = step_args


class _NoFit(StepBlocked):
    """Jev found nothing that fits below the level it chose: try another branch."""
