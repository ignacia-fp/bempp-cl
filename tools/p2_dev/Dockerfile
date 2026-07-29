ARG EXAFMM_VERSION=0.1.1
ARG BEMPP_REF=main

FROM ubuntu:24.04

LABEL description="Lightweight Bempp-cl + ExaFMM image for sphere validation"

ARG EXAFMM_VERSION
ARG BEMPP_REF

WORKDIR /tmp

RUN export DEBIAN_FRONTEND=noninteractive && \
    apt-get -qq update && \
    apt-get -yq --with-new-pkgs -o Dpkg::Options::="--force-confold" upgrade && \
    apt-get -y install \
        wget \
        git \
        gmsh \
        pkg-config \
        build-essential \
        libfftw3-dev \
        libopenblas-dev \
        python3-dev \
        python3-venv \
        python3-pip \
    && apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

ENV VIRTUAL_ENV=/bempp-env
ENV PATH=/bempp-env/bin:$PATH
RUN python3 -m venv ${VIRTUAL_ENV}

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python3 -m pip install --no-cache-dir matplotlib numpy scipy numba meshio pytest

RUN git clone -b v${EXAFMM_VERSION} https://github.com/exafmm/exafmm-t.git && \
    cd exafmm-t && \
    sed -i 's/march=native/march=ivybridge/g' setup.py && \
    python3 -m pip install --no-cache-dir .

RUN git clone --depth 1 --branch ${BEMPP_REF} https://github.com/bempp/bempp-cl.git && \
    cd bempp-cl && \
    python3 -m pip install --no-cache-dir .

WORKDIR /workspace

CMD ["/bin/bash"]
