# Build the Blackwell kernels rather than using the Colab binary.
FROM nvidia/cuda:12.9.2-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake ninja-build curl g++ libsoxr-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# renovate: datasource=github-tags depName=0xShug0/audio.cpp
ARG AUDIOCPP_VERSION=0.9.8
RUN curl -fsSL https://codeload.github.com/0xShug0/audio.cpp/tar.gz/refs/tags/v${AUDIOCPP_VERSION} -o /tmp/audio.tar.gz && \
    tar -xzf /tmp/audio.tar.gz --strip-components=1 && test -s webui/native/dist/index.html
ARG CUDA=ON
ARG CUDA_ARCHITECTURES=120-real
ARG FAMILIES=fish_audio,index_tts2,breeze_tts,ace_step,stable_audio
RUN cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DENGINE_ENABLE_CUDA=${CUDA} -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    -DENGINE_ENABLE_OPENMP=ON -DENGINE_ENABLE_NATIVE_CPU=ON \
    -DENGINE_ENABLE_VULKAN=OFF -DENGINE_BUILD_EXAMPLES=OFF -DENGINE_BUILD_TESTS=OFF \
    -DAUDIOCPP_VERSION=${AUDIOCPP_VERSION} -DAUDIOCPP_DEPLOYMENT_BUILD=ON \
    -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF -DAUDIOCPP_MODEL_SET=custom \
    -DAUDIOCPP_MODELS=${FAMILIES} -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined && \
    cmake --build build --parallel 10 --target audiocpp_server && \
    mkdir /server && cp build/bin/audiocpp_server /server && \
    find build -name '*.so*' -exec cp -P {} /server/ \;

FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgomp1 libsoxr0 ffmpeg libespeak-ng1 espeak-ng-data libmecab2 && rm -rf /var/lib/apt/lists/*
WORKDIR /server
COPY --from=build /server/ ./
USER 1000:1000
ENTRYPOINT ["/server/audiocpp_server", "--config", "/config.json"]
