"""Private local IPC for live IK, isolated from the ROS control process's GIL.

The inherited socket is the only command channel; no network listener or robot
interface is opened. Only plain arrays/dicts cross it, independent of Mod names.
"""

from dataclasses import asdict
import os
from pathlib import Path
import socket
import subprocess
import sys
from multiprocessing.connection import Connection


class GmrProcessRetargeter:
    def __init__(self, *, gmr_root=None, actual_human_height=None, input_kind="pico"):
        if input_kind != "pico":
            raise ValueError("isolated GMR worker accepts raw PICO only")
        self.input_kind = input_kind
        self.last_diagnostics = {}
        self.total_retargeted_frames = 0
        self._process = None
        parent, child = socket.socketpair()
        self._connection = Connection(parent.detach())
        env = os.environ.copy()
        # Set before the fresh interpreter imports NumPy/SciPy. Changing these
        # in an already running ROS process would not reconfigure loaded BLAS.
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[key] = "1"
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), str(child.fileno())],
                pass_fds=(child.fileno(),), env=env,
            )
            child.close()
            self._connection.send({
                "paths": list(sys.path),
                "gmr_root": None if gmr_root is None else str(gmr_root),
                "actual_human_height": actual_human_height,
                # The process leader has the framework's shared baseline; a
                # resource/control thread may have a narrower inherited role.
                "cpus": sorted(os.sched_getaffinity(os.getpid())),
            })
            self.runtime_info = self._receive(30.)["ready"]
        except BaseException:
            child.close()
            self.close()
            raise

    def _receive(self, timeout):
        if not self._connection.poll(timeout):
            self.close()  # Do not mistake a late response for the next request.
            raise RuntimeError("isolated GMR worker response timed out")
        response = self._connection.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def convert(self, window, *, reference_dt_s, max_new_frames=None):
        from .gmr_adapter import GmrMakerL01ReferenceWindow, GmrWindowPending
        self._connection.send({"window": asdict(window), "dt": reference_dt_s,
                               "max_new_frames": max_new_frames})
        response = self._receive(1.)
        self.last_diagnostics = response["diagnostics"]
        self.total_retargeted_frames = response["total_frames"]
        if response.get("pending"):
            raise GmrWindowPending()
        return GmrMakerL01ReferenceWindow(**response["reference"])

    def close(self):
        self._connection.close()
        if self._process is not None:
            try:
                self._process.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            self._process = None


def _serve(fd):
    import importlib
    import traceback
    from types import ModuleType

    connection = Connection(fd)
    try:
        config = connection.recv()
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        os.sched_setaffinity(0, config["cpus"])
        sys.path[:] = config["paths"]
        name = "_giga_wbc_isolated_ik"
        package = ModuleType(name)
        package.__path__ = [str(Path(__file__).resolve().parent)]
        sys.modules[name] = package
        adapter = importlib.import_module(f"{name}.gmr_adapter")
        converter = adapter.GmrMakerL01Retargeter(
            gmr_root=config["gmr_root"],
            actual_human_height=config["actual_human_height"], input_kind="pico",
        )
        connection.send({"ready": {"pid": os.getpid(),
                                    "cpus": sorted(os.sched_getaffinity(0)),
                                    "blas_threads": 1,
                                    "mapping_profile": converter.mapping_profile,
                                    "mapping_sha256": converter.mapping_sha256}})
        while True:
            request = connection.recv()
            try:
                reference = converter.convert(
                    adapter.PicoReferenceWindow(**request["window"]),
                    reference_dt_s=request["dt"], max_new_frames=request["max_new_frames"],
                )
                result = {"reference": asdict(reference)}
            except adapter.GmrWindowPending:
                result = {"pending": True}
            except Exception:
                connection.send({"error": traceback.format_exc()})
                continue
            result.update(diagnostics=converter.last_diagnostics,
                          total_frames=converter.total_retargeted_frames)
            connection.send(result)
    except (EOFError, BrokenPipeError):
        pass  # Parent exited or closed this Mod: no orphan worker.
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc()})
        except (EOFError, BrokenPipeError):
            pass
    finally:
        connection.close()


if __name__ == "__main__":
    _serve(int(sys.argv[1]))
