"""Files that another program is using for a moment do not stop the pipeline."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from run_pipeline import run_step
from src.utils import write_text


def failing_step(failures):
    """A step that cannot write its file the first `failures` times."""
    tries = []

    def main():
        tries.append("try")
        if len(tries) <= failures:
            raise OSError("file in use")

    return SimpleNamespace(main=main, tries=tries)


def test_text_is_written_once_the_file_is_free(tmp_path, monkeypatch):
    write, tries = Path.write_text, []

    def locked_twice(path, *args, **kwargs):
        tries.append("try")
        if len(tries) <= 2:
            raise OSError("file in use")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", locked_twice)
    write_text(tmp_path / "new_folder" / "file.txt", "done")
    assert (tmp_path / "new_folder" / "file.txt").read_text() == "done"
    with pytest.raises(OSError):
        tries.clear()
        write_text(tmp_path / "file.txt", "never", tries=2)


def test_a_failed_step_is_tried_again():
    step = failing_step(failures=1)
    run_step(step, wait=0)
    assert len(step.tries) == 2


def test_a_file_that_stays_locked_stops_the_run():
    step = failing_step(failures=2)
    with pytest.raises(OSError):
        run_step(step, wait=0)
