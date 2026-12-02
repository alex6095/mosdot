import os
import subprocess
import time
from pathlib import Path
from typing import List, Sequence, Tuple

Job = Tuple[str, List[str], Path]


def run_jobs(jobs: Sequence[Job], gpus: str, poll_sec: float = 5.0) -> None:
    gpu_ids = [g.strip() for g in str(gpus).split(',') if g.strip()]
    if not gpu_ids:
        raise ValueError('--gpus needs at least one GPU id')
    pending, running, failed = list(jobs), {}, []
    try:
        while pending or running:
            for gpu in gpu_ids:
                if gpu in running or not pending:
                    continue
                name, cmd, log_path = pending.pop(0)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE='false')
                log = log_path.open('w')
                running[gpu] = (name, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, log_path)
                print(f'[start] {name} on GPU {gpu}, log {log_path}', flush=True)
            time.sleep(poll_sec)
            for gpu, (name, proc, log, log_path) in list(running.items()):
                if proc.poll() is None:
                    continue
                log.close()
                del running[gpu]
                print(f'[done] {name} rc={proc.returncode}', flush=True)
                if proc.returncode != 0:
                    failed.append(f'{name} (rc={proc.returncode}, log {log_path})')
    finally:
        for _, proc, log, _ in running.values():
            proc.terminate()
            log.close()
    if failed:
        raise RuntimeError('failed jobs: ' + ', '.join(failed))
