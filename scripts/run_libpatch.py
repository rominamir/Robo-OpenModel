"""End-to-end public LIBERO demonstration checks, patch builders and paired test."""
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from libpatch_jobs import ROOT, D, MODELS, CONTROL, init, submit


def main():
    os.chdir(ROOT)
    if D.exists():
        raise FileExistsError("Existing run. Choose a fresh LIBPATCH_RUN name.")
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
    for script in ("libdemo","libdemo_mirror"):
        subprocess.run([".venv-sim/bin/python",f"scripts/{script}.py"],check=True)
    init()
    with ExitStack() as stack:
        children=[]
        def launch(name,cmd,gpu):
            log=stack.enter_context((D/f"{name}.log").open("x"))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu)
            p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            children.append(p)
            return p
        def supervise(proc):
            start=time.monotonic()
            while proc.poll() is None:
                if not (D/"stop").exists() and any(w.poll() is not None for w in workers):
                    raise RuntimeError("worker exited, inspect worker log")
                if time.monotonic()-start>3600:
                    raise TimeoutError(proc.args)
                time.sleep(1)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode,proc.args)
        try:
            workers=[launch(f"{m}-{i}",[".venv-sim/bin/python","-B","scripts/libpatch_jobs.py",m],"0")
                     for m in MODELS for i in range(1,4)]
            for m in MODELS:
                submit(m,"test","source",None)
                submit(m,"test","padding",CONTROL)
            supervise(launch("edit",[".venv-train/bin/python","scripts/libpatch_edit.py"],"1"))
            supervise(launch("review",[sys.executable,"scripts/libpatch_review.py"],""))
            print(D/"report.json")
        finally:
            (D/"stop").touch(exist_ok=True)
            for p in children:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait()


if __name__=="__main__":
    main()
