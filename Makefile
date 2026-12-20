SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c
export PATH := $(shell git rev-parse --path-format=absolute --git-common-dir)/dev/bin:$(PATH)
PY := idleforge services/common/media-tools/generate-audio $(shell git ls-files '*.py')
TOOLS := scripts/commits scripts/pre-push scripts/dev-tools
BASH_FILES := $(TOOLS) scripts/fetch-model.sh
SH_FILES := $(shell git ls-files 'services/*.sh')
GO := $(wildcard services/inference/*.go)
HOOK := $(shell git rev-parse --git-path hooks/pre-push)

.PHONY: check setup lint fmt fmt-check audit publication staged-secrets secrets verify-commits manifests compose ci
check:
	pre-commit run --all-files
	$(MAKE) secrets

setup:
	@for cmd in pre-commit shellcheck shfmt actionlint gitleaks ruff hadolint go gofmt; do command -v $$cmd >/dev/null || { echo "Missing $$cmd"; exit 1; }; done
	@docker compose version >/dev/null
	@python3 -c 'import yaml'
	@test "$$(git config gpg.format)" = ssh && git config --get user.signingkey >/dev/null && test -r "$$(git config --path gpg.ssh.allowedSignersFile)" || { echo 'Configure SSH signing and allowed signers first'; exit 1; }
	@test ! -e "$(HOOK)" || cmp scripts/pre-push "$(HOOK)"
	pre-commit install --install-hooks -t pre-commit -t commit-msg
	install -m755 scripts/pre-push "$(HOOK)"
	git config --local commit.gpgsign true

lint:
	python3 -m py_compile $(PY)
	ruff check --target-version py311 $(PY)
	ruff format --target-version py311 --check scripts/validate.py
	shfmt -i 2 -ci -d $(TOOLS)
	@for f in $(BASH_FILES); do bash -n "$$f"; done
	@for f in $(SH_FILES); do sh -n "$$f"; done
	shellcheck $(BASH_FILES) $(SH_FILES)
	actionlint
	hadolint --failure-threshold error $(shell git ls-files '*/Dockerfile')
	test -z "$$(gofmt -l $(GO))"
	CGO_ENABLED=0 go vet $(GO)
	CGO_ENABLED=0 go build -o /dev/null $(GO)

fmt:
	ruff format --target-version py311 $(PY)
	shfmt -i 2 -ci -w $(BASH_FILES) $(SH_FILES)
	gofmt -w $(GO)

fmt-check:
	shfmt -i 2 -ci -d $(BASH_FILES) $(SH_FILES)
	ruff format --target-version py311 --check $(PY)
	test -z "$$(gofmt -l $(GO))"

audit:
	./idleforge audit
publication:
	./idleforge audit --staged
staged-secrets:
	gitleaks git --staged --redact
secrets:
	gitleaks git --redact --log-opts='--full-history -m HEAD'
verify-commits:
	scripts/commits verify
manifests:
	python3 scripts/validate.py manifests
compose:
	env -i PATH="$$PATH" HOME="$$HOME" docker compose --env-file .env.example --profile '*' config --format json | python3 scripts/validate.py compose
ci: verify-commits check
	npx --yes --package renovate@45.32.3 renovate-config-validator --no-global renovate.json
