.PHONY: pytest ruff nox pre-commit-install clean clobber upload bump-patch bump-minor bump-major version

pytest:
	uv run pytest

ruff:
	uv run --group dev ruff check --fix --extend-select I
	uv run --group dev ruff format

nox:
	uv run --group dev noxfile.py

pre-commit-install:
	uv run --group dev pre-commit install

clean:
	find . \( -name '*.pyc' -o -name '*~' \) -print0 | xargs -0 rm -f
	find . -name '__pycache__' -type d -print0 | xargs -0 rm -rf
	find . -name '.pytest_cache' -type d -print0 | xargs -0 rm -rf
	find . -name '.ruff_cache' -type d -print0 | xargs -0 rm -rf
	rm -fr build dist

clobber: clean
	rm -fr .nox

# Manual fallback. The preferred way to publish is to push a vX.Y.Z tag,
# which triggers .github/workflows/publish.yml to run the test suite (via
# nox, across every supported Python version) and then build and publish
# via PyPI Trusted Publishing. This target needs a PyPI token configured
# locally (e.g. via UV_PUBLISH_TOKEN) since trusted publishing only works
# from within the configured GitHub Actions workflow.
upload:
	rm -fr dist
	uv build
	uv publish dist/*

# Bump the version in pyproject.toml (and re-lock uv.lock) without
# committing, tagging, or pushing anything. After running one of these,
# review the diff, commit it, then tag and push to trigger a release:
#
#   git commit -am "Bump version to $$(make -s version)"
#   git tag v$$(make -s version)
#   git push && git push --tags
bump-patch:
	uv version --bump patch

bump-minor:
	uv version --bump minor

bump-major:
	uv version --bump major

version:
	@uv version --short
