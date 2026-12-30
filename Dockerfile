FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev python3 python3-pip python3-numpy ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --break-system-packages "tokenizers<1"
ENV LUT_BITNET_MARCH=x86-64-v3
WORKDIR /work
COPY . /work
RUN python3 build.py && python3 service/service.py build
CMD ["bash"]
