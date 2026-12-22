"""A step whose output file is in use gets one more try."""

from types import SimpleNamespace

import pytest

from run_pipeline import run_step


def failing_step(failures):
    """A step that cannot write its file the first `failures` times."""
    tries = []

    def main():
        tries.append("try")
        if len(tries) <= failures:
            raise OSError("file in use")

    return SimpleNamespace(main=main, tries=tries)


def test_a_failed_write_is_tried_again():
    step = failing_step(failures=1)
    run_step(step, wait=0)
    assert len(step.tries) == 2


def test_a_file_that_stays_locked_stops_the_run():
    step = failing_step(failures=2)
    with pytest.raises(OSError):
        run_step(step, wait=0)
