"""
v00 GPR file reader wrapper.

Uses v00readerV2.GPR2DLoader when v00readerV2.py is in the project root (same dir
as create_real_clutter.py). Otherwise uses CURSOR_GPR_PATH or --v00_reader_path.
"""

from __future__ import annotations

import os
import sys
from typing import Callable

import numpy as np


def _read_v00_via_gpr2dloader(filepath: str) -> np.ndarray:
    """Use GPR2DLoader from v00readerV2 (already imported) to load one v00 file."""
    import v00readerV2
    loader = v00readerV2.GPR2DLoader()
    base_path = os.path.dirname(os.path.abspath(filepath))
    line_name = os.path.splitext(os.path.basename(filepath))[0]
    data = loader.load_data(base_path, line_name, data_type="v00", verbose=False)
    # data is (samples_per_trace, num_traces) = (time_steps, num_traces), int16
    return np.asarray(data, dtype=np.float32)


def _read_v00_simple(
    filepath: str,
    samples_per_trace: int = 512,
    num_traces: int | None = None,
    est_header_bytes: int = 1024,
) -> np.ndarray:
    """
    Lightweight .v00 reader with minimal dependencies.

    Matches the core logic of v00readerV2.GPR2DLoader._load_v00:
    - int16 samples
    - header size inferred from file size
    - output shape: (time_steps, num_traces)
    """
    dtype = np.int16
    dtype_size = np.dtype(dtype).itemsize
    file_size = os.path.getsize(filepath)

    if num_traces is None:
        est_data = max(0, file_size - est_header_bytes)
        num_traces = est_data // (samples_per_trace * dtype_size)
        num_traces = int(max(1, num_traces))

    expected_data_size = int(samples_per_trace * num_traces * dtype_size)
    header_size = int(max(0, file_size - expected_data_size))

    with open(filepath, "rb") as f:
        f.seek(header_size)
        raw = np.fromfile(f, dtype=dtype)

    expected = int(samples_per_trace * num_traces)
    if raw.size != expected:
        raw = np.pad(raw[:expected], (0, max(0, expected - raw.size)))

    data = raw.reshape(num_traces, samples_per_trace).T
    return np.asarray(data, dtype=np.float32)


def load_v00_reader(
    reader_path: str | None = None,
    *,
    samples_per_trace: int = 512,
    num_traces: int | None = None,
) -> Callable[[str], np.ndarray]:
    """
    Load the v00 reader. Prefers local v00readerV2.py in project root, then CURSOR_GPR_PATH / --v00_reader_path.

    Returns a callable read_v00(filepath: str) -> np.ndarray (2D, float32, shape (time_steps, num_traces)).
    """
    # 1) Try local v00readerV2 in project root (same dir as create_real_clutter.py, which is on sys.path)
    try:
        import v00readerV2  # noqa: F401
        if hasattr(v00readerV2, "GPR2DLoader"):
            return _read_v00_via_gpr2dloader
    except Exception:
        pass

    # 2) External path
    path = reader_path or os.environ.get("CURSOR_GPR_PATH", "").strip()
    if path and os.path.isdir(path):
        path = os.path.abspath(path)
        if path not in sys.path:
            sys.path.insert(0, path)

        reader_module = None
        if os.path.isdir(os.path.join(path, "gpr_readers")):
            try:
                import gpr_readers  # noqa: F401
                reader_module = __import__("gpr_readers")
            except ImportError:
                pass

        if reader_module is None and os.path.isfile(os.path.join(path, "v00readerV2.py")):
            import importlib.util
            spec = importlib.util.spec_from_file_location("v00readerV2", os.path.join(path, "v00readerV2.py"))
            if spec and spec.loader:
                reader_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(reader_module)

        if reader_module is not None:
            if hasattr(reader_module, "GPR2DLoader"):
                def read_v00_ext(filepath: str) -> np.ndarray:
                    loader = reader_module.GPR2DLoader()
                    base_path = os.path.dirname(os.path.abspath(filepath))
                    line_name = os.path.splitext(os.path.basename(filepath))[0]
                    data = loader.load_data(base_path, line_name, data_type="v00", verbose=False)
                    return np.asarray(data, dtype=np.float32)
                return read_v00_ext
            for name in ("read_v00", "read", "load_v00", "load"):
                fn = getattr(reader_module, name, None)
                if callable(fn):
                    def read_v00(filepath: str) -> np.ndarray:
                        out = fn(filepath)
                        if not isinstance(out, np.ndarray):
                            out = np.asarray(out, dtype=np.float32)
                        if out.ndim == 1:
                            out = out[:, np.newaxis]
                        return np.asarray(out, dtype=np.float32)
                    return read_v00

    # 3) Fallback: simple binary reader (no extra deps beyond numpy)
    def read_v00_fallback(filepath: str) -> np.ndarray:
        return _read_v00_simple(
            filepath,
            samples_per_trace=samples_per_trace,
            num_traces=num_traces,
        )

    return read_v00_fallback
