# Publishing and updates

## Developer setup

Use a full clone. Install Make, pre-commit, Python 3.11+ with PyYAML for development, and the Docker Compose plugin. On x86-64 Linux, `scripts/dev-tools` installs checksum-verified copies of Go, Ruff, ShellCheck, shfmt, Hadolint, actionlint and Gitleaks under Git's private `dev/` directory. You can also supply these tools on PATH. Runtime commands need none of these developer tools.

Configure `gpg.format=ssh`, `user.signingkey` and `gpg.ssh.allowedSignersFile` with trusted public keys. Run `make setup` to enable local signing and install the pre-commit, commit-msg and pre-push hooks. The first hook installation needs network access. Review any existing hooks before replacing them.

Use Conventional Commits such as `fix(audio): release the GPU lease`. Leave a blank line before the body. Every commit after `fac9ddf` must have a trusted SSH signature and a valid message, including merge and automation commits. Review automated updates and create signed commits locally when necessary. Pre-push checks outgoing history, including new branches and tags. Fetch first if the remote base is missing locally.

- `make check` runs hooks on tracked files and scans HEAD history. Whitespace fixes can modify files. Review and stage them separately.
- `make lint`, `make manifests` and `make compose` check code, recovery metadata, routing and service configuration without starting services. Compose uses `.env.example` in a clean environment.
- `make fmt-check` reports outstanding formatting work. `make fmt` rewrites source files. Keep bulk formatting separate from functional changes.
- `make verify-commits` checks new history. `make ci` also runs `make check` and the Renovate validator via npx. GitHub runs Trivy separately.

Set the GitHub Actions repository variable `SSH_ALLOWED_SIGNERS` to reviewed public allowed-signers lines before enabling the required check. Keep personal identifiers out of that variable. CI fails closed if it is missing.

## Publication review

Run `./idleforge audit` before staging. Review every finding locally. Never force-add local environments, workflows, runtime data, model weights or nested repositories. Stage only reviewed files, then run:

```sh
./idleforge audit --staged
git diff --cached --stat
git diff --cached
```

Rescan after each staging change. The scan covers the entire index, not unstaged edits or prior commits. Check your author email before committing. Use GitHub's no-reply address for privacy. Revoke any committed credentials and clean history before pushing. CI runs too late to prevent disclosure.

Verify rights in original contributions and upstream notices before release. Publish recipes, not built images. Test recovery from a clean checkout before announcing a release.

On GitHub enable Issues for the dependency dashboard, private vulnerability reporting, secret scanning, push protection and Dependabot alerts. Install the hosted Renovate app only on this repository. Do not enable a second version-update bot. Renovate schedules routine updates on Monday from 00:00 to 06:00 UTC, limits concurrent ordinary PRs to five and requires dashboard approval for major, CUDA and PyTorch changes. Review every merge manually.

Require the validate check on the default branch. The workflow runs static checks on GitHub-hosted Linux with read-only repository access. Trivy blocks high and critical secrets and configuration findings in the checkout. It does not scan built images or installed dependencies. Do not run untrusted contributions on your workstation. Before deploying, review release tags and licenses, build locally and test model loading, switching, generation and transcription.
