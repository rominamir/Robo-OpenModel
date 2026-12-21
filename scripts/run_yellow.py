"""Orchestrate a fresh two-GPU reconstruction. See docs/yellow-grasp.md."""
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from yellow_jobs import D, QUEUE, ROOT, PADDING, init, submit


def supervise(workers, task, limit=3600):
    start = time.monotonic()
    while task.poll() is None:
        if not (QUEUE/"stop").exists() and any(p.poll() is not None for p in workers):
            raise RuntimeError("simulation worker exited")
        if time.monotonic()-start>limit:
            raise TimeoutError(task.args)
        time.sleep(1)
    if task.returncode:
        raise subprocess.CalledProcessError(task.returncode, task.args)


def main():
    os.chdir(ROOT)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", LP_NUM_THREADS="2",
                      MUJOCO_GL="osmesa")
    if D.exists():
        raise FileExistsError("Set YELLOW_RUN to a new artifact directory name")
    init()
    with ExitStack() as stack:
        children = []
        def launch(label,cmd,gpu):
            f = stack.enter_context((D/(label+".log")).open("x"))
            child = subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
            children.append(child)
            return child
        try:
            submit("dev","source",[])
            workers = [launch(f"worker{i}",[".venv-sim/bin/python","-B","scripts/yellow_worker.py",
                        str(QUEUE),"0"],"0") for i in range(6)]
            for panel in ("dev","check"):
                submit(panel,"padding",[PADDING])
            submit("check","source",[])
            supervise(workers,launch("editor",[".venv-train/bin/python","scripts/yellow_editors.py"],"1"))
            supervise(workers,launch("review",[sys.executable,"scripts/yellow_review.py"],""))
            print(D/"report.json")
        finally:
            (QUEUE/"stop").touch(exist_ok=True)
            for child in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait()


if __name__=="__main__":
    main()
