import contextlib
import datetime as dt
import os
import sys

from .tools import ensure_dir, namespace_to_dict, save_json


class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return bool(self.streams and getattr(self.streams[0], "isatty", lambda: False)())


def make_run_id():
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def prepare_run_artifacts(base_out_dir, runner_name, args):
    ensure_dir(base_out_dir)
    run_id = make_run_id()
    logs_dir = os.path.join(base_out_dir, "logs")
    params_dir = os.path.join(base_out_dir, "params")
    ensure_dir(logs_dir)
    ensure_dir(params_dir)

    log_path = os.path.join(logs_dir, f"{runner_name}_{run_id}.log")
    args_path = os.path.join(params_dir, f"{runner_name}_{run_id}.json")

    payload = namespace_to_dict(args)
    payload["runner"] = runner_name
    payload["run_id"] = run_id
    save_json(payload, args_path)
    return {"run_id": run_id, "log_path": log_path, "args_path": args_path}


@contextlib.contextmanager
def tee_output(log_path):
    ensure_dir(os.path.dirname(log_path))
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with open(log_path, "w", encoding="utf-8") as handle:
        sys.stdout = _TeeStream(original_stdout, handle)
        sys.stderr = _TeeStream(original_stderr, handle)
        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
