# Publishing and updates

Run `./idleforge audit` before staging. Review every finding locally. Never force-add local environments, workflows, runtime data, model weights or nested repositories. Stage only reviewed files, then run:

```sh
./idleforge audit --staged
git diff --cached --stat
git diff --cached
```

The staged scan checks the whole Git index, including previously tracked files, not unstaged edits or prior commits. Repeat after any staging change. Check your Git author email before committing; use GitHub's no-reply address for privacy. If a credential entered history, revoke it and clean the history before pushing. CI runs after upload and cannot prevent disclosure.

Verify rights in original contributions and upstream notices before release. Publish recipes, not built images. Test recovery from a clean checkout before announcing a release.

On GitHub enable Issues for the dependency dashboard, private vulnerability reporting, secret scanning, push protection and Dependabot alerts. Install the hosted Renovate app only on this repository. Do not enable a second version-update bot. Renovate schedules routine updates on Monday from 00:00 to 06:00 UTC, limits concurrent ordinary PRs to five and requires dashboard approval for major, CUDA and PyTorch changes. Review every merge manually.

Require the validate check on the default branch. The workflow runs static checks on GitHub-hosted Linux with read-only repository access. Trivy blocks high and critical secrets and configuration findings in the checkout. It does not scan built images or installed dependencies. Do not run untrusted contributions on your workstation. Before deploying, review release tags and licenses, build locally and test model loading, switching, generation and transcription.
