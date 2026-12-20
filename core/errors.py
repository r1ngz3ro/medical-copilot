"""Exception shared by every step of the consultation pipeline."""


class PipelineError(RuntimeError):
    """A step could not produce a usable result (unreadable folder, corpus not
    indexed, unusable model reply...). The message is French and shown to the user."""
