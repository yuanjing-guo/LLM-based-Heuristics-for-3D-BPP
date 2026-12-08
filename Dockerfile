FROM python:3.10-slim-bookworm AS dependencies

# pynput pulls in evdev on Linux, which needs the kernel input headers to build.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-demo.txt ./
RUN python -m pip install --no-cache-dir --no-compile --prefix=/install -r requirements-demo.txt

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
        libsm6 libxext6 libxrender1 xauth xvfb util-linux tini \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dependencies /install/ /usr/local/
RUN python -m pip check

WORKDIR /workspace
COPY --chown=1000:1000 . .
RUN chown 1000:1000 /workspace

# Give xvfb-run a non-PID-1 parent for its X server readiness signal.
# A Linux bind mount can have a different owner on each workstation.
# Drop privileges before starting either the X server or the Python process.
ENTRYPOINT ["/bin/sh", "-ec", \
    "set -- tini -g -- xvfb-run -a \"$@\"; if [ \"$(id -u)\" = 0 ]; then set -- setpriv --reuid=$(stat -c %u .) --regid=$(stat -c %g .) --clear-groups --no-new-privs \"$@\"; fi; exec \"$@\"", \
    "--"]
CMD ["python", "run.py", "--list"]
