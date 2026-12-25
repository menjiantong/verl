# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run Ray's existing Python GC callback on the NPU of its training worker."""

import os
import threading
from pathlib import Path


def bind_ray_gc_device(device, rank, directory, npu):
    from ray._private.gc_collect_manager import PythonGCThread

    threads = [t for t in threading.enumerate() if isinstance(t, PythonGCThread) and t.is_alive()]
    if len(threads) != 1:
        raise RuntimeError(f"Expected one Ray Python GC thread in training worker, got {len(threads)}")
    thread = threads[0]
    device = int(device)
    rank = int(rank)
    previous = getattr(thread, "_dsv41_gc_assignment", None)
    if previous is not None:
        if previous != (rank, device):
            raise RuntimeError(f"Ray GC worker changed assignment from {previous} to {(rank, device)}")
        return
    original = thread._gc_collect_func
    if not callable(original):
        raise RuntimeError("Missing Ray GC collection function")
    out = Path(directory) / "gc-audit"
    out.mkdir(exist_ok=True)
    identity = f"{rank} {device} {os.getpid()} {thread.native_id}\n"
    completed = False

    def collect_on_worker_device():
        nonlocal completed
        # Device selection is thread-local. In particular do not save and
        # restore a default device that this rank never opened.
        npu.set_device(device)
        if int(npu.current_device()) != device:
            raise RuntimeError("Ray GC did not select the training device")
        result = original()
        if not completed:
            (out / f"{rank}.collected").write_text(identity)
            completed = True
        return result

    thread._gc_collect_func = collect_on_worker_device
    thread._dsv41_gc_assignment = rank, device
    (out / f"{rank}.bound").write_text(identity)
