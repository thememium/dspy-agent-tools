"""Explicitly awaitable variants of the public dual-mode tools."""

from collections.abc import Callable, Coroutine
from functools import wraps
from typing import Any, cast

import dspy_agent_tools as _tools


def _async[**P, R](func: Callable[P, R]) -> Callable[P, Coroutine[Any, Any, R]]:
    @wraps(func)
    async def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
        return await cast(Coroutine[Any, Any, R], func(*args, **kwargs))

    return invoke


bash_curl = _async(_tools.bash_curl)
bash_exec = _async(_tools.bash_exec)
bash_fetch = _async(_tools.bash_fetch)
bash_find = _async(_tools.bash_find)
bash_find_batch = _async(_tools.bash_find_batch)
bash_glob = _async(_tools.bash_glob)
bash_glob_batch = _async(_tools.bash_glob_batch)
bash_ls = _async(_tools.bash_ls)
bash_ripgrep = _async(_tools.bash_ripgrep)
bash_ripgrep_batch = _async(_tools.bash_ripgrep_batch)
browser = _async(_tools.browser)
browser_close = _async(_tools.browser_close)
browser_cookies = _async(_tools.browser_cookies)
browser_evaluate = _async(_tools.browser_evaluate)
browser_network = _async(_tools.browser_network)
browser_open = _async(_tools.browser_open)
browser_pdf = _async(_tools.browser_pdf)
browser_record_start = _async(_tools.browser_record_start)
browser_record_stop = _async(_tools.browser_record_stop)
browser_restore_tabs = _async(_tools.browser_restore_tabs)
browser_save_tabs = _async(_tools.browser_save_tabs)
browser_screenshot = _async(_tools.browser_screenshot)
browser_snapshot = _async(_tools.browser_snapshot)
browser_tabs = _async(_tools.browser_tabs)
browser_wait_response = _async(_tools.browser_wait_response)
delete_file = _async(_tools.delete_file)
edit_file = _async(_tools.edit_file)
read_file = _async(_tools.read_file)
web_news = _async(_tools.web_news)
web_search = _async(_tools.web_search)
write_file = _async(_tools.write_file)

__all__ = [
    "bash_curl",
    "bash_exec",
    "bash_fetch",
    "bash_find",
    "bash_find_batch",
    "bash_glob",
    "bash_glob_batch",
    "bash_ls",
    "bash_ripgrep",
    "bash_ripgrep_batch",
    "browser",
    "browser_close",
    "browser_cookies",
    "browser_evaluate",
    "browser_network",
    "browser_open",
    "browser_pdf",
    "browser_record_start",
    "browser_record_stop",
    "browser_restore_tabs",
    "browser_save_tabs",
    "browser_screenshot",
    "browser_snapshot",
    "browser_tabs",
    "browser_wait_response",
    "delete_file",
    "edit_file",
    "read_file",
    "web_news",
    "web_search",
    "write_file",
]
