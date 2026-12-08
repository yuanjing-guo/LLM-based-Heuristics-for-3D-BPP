FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYNPUT_BACKEND=dummy \
    MUJOCO_GL=glx \
    LIBGL_ALWAYS_SOFTWARE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libgl1-mesa-dri libglx-mesa0 libglfw3 libglib2.0-0 \
        libsm6 libxext6 libxrender1 xauth xvfb util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt requirements-demo.txt ./
RUN python -m pip install --no-cache-dir -r requirements-demo.txt \
    && python -m pip check

COPY --chown=1000:1000 . .
RUN chown 1000:1000 /workspace

# A Linux bind mount can have a different owner on each workstation.
# Drop privileges before starting either the X server or the Python process.
ENTRYPOINT ["/bin/sh", "-ec", \
    "set -- xvfb-run -a \"$@\"; if [ \"$(id -u)\" = 0 ]; then set -- setpriv --reuid=$(stat -c %u .) --regid=$(stat -c %g .) --clear-groups --no-new-privs \"$@\"; fi; exec \"$@\"", \
    "--"]
CMD ["python", "run.py", "--list"]
