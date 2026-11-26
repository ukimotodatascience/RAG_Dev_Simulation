"""一つのホスト上の通常CLI照会に共通の実行枠を割り当てる。"""

from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep


class CliBusyError(Exception):
    """待機期限内にCLI実行枠が空かなかった。"""


@contextmanager
def cli_slot(directory: Path, slots: int, wait_seconds: float):
    """同じログディレクトリを使うプロセス間で実行枠を共有する。"""
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + wait_seconds
    while True:
        for number in range(slots):
            with (directory / f"slot-{number}.lock").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise CliBusyError
        sleep(min(0.05, remaining))
