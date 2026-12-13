FROM nvidia/cuda:13.2.0-runtime-ubuntu24.04
WORKDIR /opt/basalt
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
# renovate: datasource=github-tags depName=jesdga95/basalt
ARG BASALT_VERSION=0.7.3
ADD https://github.com/jesdga95/basalt/releases/download/v${BASALT_VERSION}/basalt-v${BASALT_VERSION}-linux-x64.tar.gz /tmp/basalt.tar.gz
RUN tar xzf /tmp/basalt.tar.gz --strip-components=1 && rm /tmp/basalt.tar.gz
ENV PATH="/opt/venv/bin:${PATH}"
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
USER 1000:1000
ENTRYPOINT ["bin/basalt", "serve", "--config", "/state/config.json"]
