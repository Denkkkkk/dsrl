FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PYTHONUNBUFFERED=1

ARG UBUNTU_APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ubuntu
ARG ROS_APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros
ARG APT_RETRIES=5
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
ARG PIP_DEFAULT_TIMEOUT=120
ARG PIP_RETRIES=10
ARG MUJOCO210_URL=https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz
ARG MUJOCO_PIP_INDEX_URL=https://pypi.org/simple
ARG http_proxy
ARG https_proxy
ARG all_proxy
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG ALL_PROXY
ARG no_proxy
ARG NO_PROXY

ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}
ENV PIP_DEFAULT_TIMEOUT=${PIP_DEFAULT_TIMEOUT}
ENV PIP_RETRIES=${PIP_RETRIES}
ENV MUJOCO_GL=egl
ENV MUJOCO_DIR=/root/.mujoco
ENV MUJOCO_PATH=${MUJOCO_DIR}/mujoco210
ENV MUJOCO_PY_MUJOCO_PATH=${MUJOCO_DIR}/mujoco210
ENV http_proxy=${http_proxy}
ENV https_proxy=${https_proxy}
ENV all_proxy=${all_proxy}
ENV HTTP_PROXY=${HTTP_PROXY}
ENV HTTPS_PROXY=${HTTPS_PROXY}
ENV ALL_PROXY=${ALL_PROXY}
ENV no_proxy=${no_proxy}
ENV NO_PROXY=${NO_PROXY}
ENV LD_LIBRARY_PATH=${MUJOCO_DIR}/mujoco210/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH}

SHELL ["/bin/bash", "-lc"]

# Base OS utilities and ROS apt source setup.
RUN sed -i "s|http://archive.ubuntu.com/ubuntu/|${UBUNTU_APT_MIRROR}/|g" /etc/apt/sources.list \
    && sed -i "s|http://security.ubuntu.com/ubuntu/|${UBUNTU_APT_MIRROR}/|g" /etc/apt/sources.list

RUN apt-get update && apt-get install -y --no-install-recommends \
    apt-transport-https \
    ca-certificates \
    curl \
    gpg \
    gnupg2 \
    lsb-release \
    locales \
    software-properties-common \
    tzdata \
    && locale-gen en_US en_US.UTF-8 \
    && update-locale LANG=en_US.UTF-8 \
    && printf 'Acquire::Retries "%s";\nAcquire::ForceIPv4 "true";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' "${APT_RETRIES}" > /etc/apt/apt.conf.d/80-retries \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSL "https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc" \
    | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] ${ROS_APT_MIRROR}/ubuntu/ $(lsb_release -sc) main" \
    > /etc/apt/sources.list.d/ros1.list

# ROS Noetic + common simulation and build dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ffmpeg \
    git \
    libegl1 \
    libgl1 \
    libgl1-mesa-dev \
    libglib2.0-0 \
    libglu1-mesa-dev \
    libglvnd0 \
    libglx0 \
    libgles2 \
    libglew-dev \
    libosmesa6-dev \
    libsm6 \
    libxext6 \
    libxrender1 \
    pkg-config \
    python-is-python3 \
    python3-dev \
    python3-dill \
    python3-h5py \
    python3-numpy \
    python3-opencv \
    python3-pip \
    python3-rospkg \
    python3-rosdep \
    python3-rosinstall \
    python3-vcstools \
    python3-yaml \
    ros-noetic-cv-bridge \
    ros-noetic-desktop-full \
    ros-noetic-gazebo-ros-pkgs \
    ros-noetic-image-transport \
    ros-noetic-joint-state-publisher \
    ros-noetic-joint-state-publisher-gui \
    ros-noetic-moveit \
    ros-noetic-robot-state-publisher \
    ros-noetic-tf \
    ros-noetic-tf2-ros \
    ros-noetic-xacro \
    && rm -rf /var/lib/apt/lists/*

RUN rosdep init || true && rosdep update || true

# System Python (3.8) packages for ROS replay / bridge scripts.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-catkin-pkg \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir hydra-core

# Micromamba (Python 3.9) environment for DSRL training/inference.
ARG MAMBA_ROOT_PREFIX=/opt/micromamba
ENV MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX}
ENV PATH=${MAMBA_ROOT_PREFIX}/bin:${PATH}

RUN curl -Ls "https://micro.mamba.pm/api/micromamba/linux-64/latest" \
    | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba

RUN micromamba create -y -n dsrl python=3.9 pip \
    && micromamba clean --all --yes

RUN mkdir -p "${MUJOCO_DIR}" \
    && curl -fL --retry "${APT_RETRIES}" --connect-timeout 30 "${MUJOCO210_URL}" -o /tmp/mujoco210.tar.gz \
    && tar -xzf /tmp/mujoco210.tar.gz -C "${MUJOCO_DIR}" \
    && rm -f /tmp/mujoco210.tar.gz

WORKDIR /workspace/dsrl
COPY . /workspace/dsrl

RUN printf 'mujoco==3.4.0\nmujoco-py==2.1.2.14\n' > /tmp/dsrl-constraints.txt \
    && micromamba run -n dsrl pip install --no-cache-dir \
        --index-url "${MUJOCO_PIP_INDEX_URL}" \
        --trusted-host pypi.org \
        --trusted-host files.pythonhosted.org \
        --only-binary=:all: \
        --no-deps \
        mujoco==3.4.0 \
    && micromamba run -n dsrl pip install --no-cache-dir mujoco-py==2.1.2.14 \
    && grep -vE '^(mujoco|mujoco-py)==.*$' dsrl-requirements.txt > /tmp/dsrl-requirements.nomj.txt \
    && micromamba run -n dsrl pip install --no-cache-dir \
        -c /tmp/dsrl-constraints.txt \
        -r /tmp/dsrl-requirements.nomj.txt \
    && micromamba run -n dsrl pip install --no-cache-dir -e diffusion_policy \
    && micromamba run -n dsrl pip install --no-cache-dir -e stable-baselines3

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/bootstrap_catkin.sh /usr/local/bin/bootstrap_catkin.sh

RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/bootstrap_catkin.sh \
    && printf '#!/usr/bin/env bash\nexec micromamba run -n dsrl python "$@"\n' > /usr/local/bin/python_dsrl \
    && printf '#!/usr/bin/env bash\nexec micromamba run -n dsrl pip "$@"\n' > /usr/local/bin/pip_dsrl \
    && chmod +x /usr/local/bin/python_dsrl /usr/local/bin/pip_dsrl

# Pre-build catkin workspace inside image. If host bind mount overrides it,
# entrypoint will rebuild when needed.
RUN source /opt/ros/noetic/setup.bash \
    && cd /workspace/dsrl/aloha_sim_ws \
    && rosdep install --from-paths src --ignore-src -r -y || true \
    && catkin_make

WORKDIR /workspace/dsrl
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
