FROM node:22-bookworm-slim AS build
WORKDIR /app
# renovate: datasource=github-tags depName=tristmeister/HEISS-UI
ARG HEISS_VERSION=0.18.2
ADD https://codeload.github.com/tristmeister/HEISS-UI/tar.gz/refs/tags/v${HEISS_VERSION} /tmp/heiss.tar.gz
RUN tar xzf /tmp/heiss.tar.gz --strip-components=1 && npm ci --no-audit --no-fund --ignore-scripts && npm run build && npm prune --omit=dev --ignore-scripts
COPY lease.patch /tmp/
RUN apt-get update && apt-get install -y --no-install-recommends patch && patch -p1 < /tmp/lease.patch

FROM python:3.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/bin/node /usr/local/bin/node
WORKDIR /app
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
COPY --from=build /app/server ./server
COPY --from=build /app/scripts ./scripts
COPY --from=build /app/workflows ./workflows
COPY --from=build /app/package.json ./
COPY --from=build /app/LICENSE ./
ENV NODE_ENV=production HEISS_FFMPEG_PATH=/usr/bin/ffmpeg HEISS_NO_BROWSER=1
USER 1000:1000
CMD ["node", "server/index.js"]
