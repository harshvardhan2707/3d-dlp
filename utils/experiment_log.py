"""Slurm job metadata and GPU sampling."""
import csv
from datetime import datetime, timezone
import io
import json
import os
import subprocess

import torch

MIB = 1024 ** 2


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(message):
    print(f'[{utc()}] {message}', flush=True)


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def nvidia_csv(kind, fields, gpu=None):
    cmd = ['nvidia-smi', f'--query-{kind}={",".join(fields)}', '--format=csv,noheader,nounits']
    if gpu is not None:
        cmd.extend(['-i', gpu])
    output = subprocess.check_output(cmd, text=True, timeout=12)
    return [[part.strip() for part in row] for row in csv.reader(io.StringIO(output)) if row]


def gpu_metadata():
    props = torch.cuda.get_device_properties(0)
    fields = ('uuid', 'name', 'pci.bus_id', 'memory.total', 'driver_version')
    uuid = str(getattr(props, 'uuid', '')).lower().removeprefix('gpu-')
    devices = nvidia_csv('gpu', fields)
    selected = next((r for r in devices if r[0].lower().removeprefix('gpu-') == uuid), None)
    if selected is None and len(devices) == 1:
        selected = devices[0]
    if selected is None:
        ids = os.environ.get('SLURM_JOB_GPUS', os.environ.get('CUDA_VISIBLE_DEVICES', '')).split(',')
        selected = nvidia_csv('gpu', fields, ids[0] or '0')[0]
    return dict(zip(fields, selected), torch_device=props.name, compute_capability=[props.major, props.minor],
                pid=os.getpid(), torch_total_mib=round(props.total_memory / MIB, 2))


def monitor_gpu(gpu, path, stop):
    fields = ('memory.used', 'memory.free', 'utilization.gpu', 'utilization.memory',
              'temperature.gpu', 'power.draw', 'clocks.sm', 'clocks.mem', 'pstate')
    with path.open('w', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(('utc', 'gpu_uuid', *fields, 'training_pid_memory_mib'))
        while not stop.is_set():
            try:
                values = nvidia_csv('gpu', fields, gpu)[0]
                apps = nvidia_csv('compute-apps', ('gpu_uuid', 'pid', 'used_gpu_memory'))
                memory = next((used for uid, pid, used in apps if uid == gpu and pid == str(os.getpid())), '')
                writer.writerow((utc(), gpu, *values, memory))
            except (OSError, subprocess.SubprocessError, IndexError) as e:
                log(f'NVIDIA telemetry sample failed: {e}')
            stop.wait(2)
