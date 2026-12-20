#!/usr/bin/env bash
set -euo pipefail

ENV_PREFIX=/opt/fl-secure-env
MAMBA=/opt/micromamba/bin/micromamba

if [[ ! -x "$MAMBA" ]]; then
    apt-get update -qq
    apt-get install -y -qq bzip2 curl
    mkdir -p /opt/micromamba/bin /tmp/mm-bootstrap
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xvj -C /tmp/mm-bootstrap bin/micromamba >/dev/null
    install -m 0755 /tmp/mm-bootstrap/bin/micromamba "$MAMBA"
fi

if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    MAMBA_ROOT_PREFIX=/opt/micromamba "$MAMBA" create -y \
      -p "$ENV_PREFIX" \
      -c https://repo.anaconda.com/pkgs/main -c pytorch -c conda-forge \
      python=3.9 numpy=1.23.5 \
      pytorch=1.8.1=py3.9_cpu_0 cpuonly torchcsprng=0.2.1=py39_cpu \
      mkl=2021.4.0 intel-openmp=2021.4.0 pip
fi

"$MAMBA" install -y -p "$ENV_PREFIX" -c conda-forge \
  pandas=2.1.4 pyarrow=17.0.0 scikit-learn=1.3.2 joblib=1.4.2
"$MAMBA" run -p "$ENV_PREFIX" python -m pip install --no-deps \
  opacus==1.2.0 opt-einsum==3.4.0

"$MAMBA" run -p "$ENV_PREFIX" python - <<'PY'
import torch
import torchcsprng
from opacus import PrivacyEngine

generator = torchcsprng.create_random_device_generator("/dev/urandom")
torch.rand(1, generator=generator)
engine = PrivacyEngine(accountant="rdp", secure_mode=True)
print(f"Secure WSL environment ready: torch={torch.__version__}, "
      f"Opacus={__import__('opacus').__version__}, secure_mode={engine.secure_mode}")
PY
