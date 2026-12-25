# Security boundaries

This stack assumes a trusted single-user workstation. The manager controls the Docker daemon via its socket and sees host processes. Treat changes to its code, images, mounts and router configuration as privileged host changes. Do not give untrusted users access to the lease socket or Docker.

Services use host networking. Loopback does not isolate other local users. Caddy filters source networks and hosts, not individual users. Do not expose these endpoints directly to the Internet. Use a trusted network and separate authentication where needed. Verify firewall rules and listener addresses after upgrades.

The CPU fallback services (`d3-cpu`, `fim-cpu`) bind to 127.0.0.1 only (ports 18085/18086), mount models read-only, and drop all capabilities. They start by default and lazy-load models on first request.

Review upstream release tags, container builds, custom nodes and model sources before running them. Tags can move. A checksum alone does not establish trust. Keep credentials, microphone recordings, prompts and unencrypted backups private.

Report vulnerabilities through GitHub's private vulnerability reporting feature when enabled, or contact the maintainer privately. Include affected revision, impact and sanitized reproduction steps. Do not post credentials, private workflows, logs or sensitive details in public issues.
