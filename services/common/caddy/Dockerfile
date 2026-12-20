# renovate: datasource=github-tags depName=caddyserver/caddy
ARG CADDY_VERSION=2.11.9
FROM caddy:${CADDY_VERSION}-builder-alpine AS builder
ARG CADDY_VERSION
# renovate: datasource=github-tags depName=caddy-dns/cloudflare
ARG CLOUDFLARE_VERSION=0.2.4
RUN xcaddy build "v${CADDY_VERSION}" --with github.com/caddy-dns/cloudflare@v${CLOUDFLARE_VERSION}

FROM caddy:${CADDY_VERSION}-alpine
COPY --from=builder /usr/bin/caddy /usr/bin/caddy
RUN setcap cap_net_bind_service=+ep /usr/bin/caddy
USER 1000:1000
