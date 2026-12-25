# jepas

## Project

This is a public repository of hands-on experiments with Joint-Embedding Predictive Architectures (JEPAs).

A JEPA learns representations by predicting an abstract embedding of a masked or target input from context in a shared representation space, rather than reconstructing raw pixels, waveforms, or text tokens.

The root `README.md` serves as the index of experiments in this repository. Each experiment lives in its own top-level directory (for example, `cd-jepa/`) with a `README.md` describing the hypothesis, data, model, training setup, and evaluation protocol.

## Writing

- Be concise, precise, and information-dense. Be brief. Do not waste time or tokens.
- Avoid unnecessary jargon in instructions, plans, code comments, documentation, messages, commits, pull requests, reports, and explanations. Use plain, concrete language; when an exact technical term is necessary, define it clearly at first use.
- No flattery. No emojis.
- Do not claim credit in commit messages and pull request descriptions.
- Commit messages and pull request descriptions should be 2 - 3 sentences, each on its own line. In pull request descriptions (GitHub-flavored markdown), put a blank line between sentences so each renders as its own paragraph, and wrap code identifiers (filenames, paths, environment variables, commands, module and symbol names) in backticks.
- When giving feedback, seek only the truth. Do not coddle or soften conclusions.

## Process

- This is a public repository. Never commit sensitive details: no credentials, API tokens, SSH configuration, private hostnames, personal usernames, local absolute paths, model weights, checkpoints, or large datasets. Always respect `.gitignore`.
- Use command-line tools instead of complicated tool servers whenever possible.
- Attention to detail is part of correctness. Immediately before each consequential action, inspect the relevant current state and confirm the exact details that govern it: target, constraints, assumptions, inputs, and expected result. Do not rely on stale context or a generic plan when the details can be checked.
- Immediately before modifying `AGENTS.md`, re-read its current on-disk contents to discover updates made since the task began. Incorporate those updates as appropriate, preserve unrelated changes, and never overwrite the file from a stale snapshot.
- Create and maintain an explicit checklist for every nontrivial task. Derive it from the user's request and all applicable process instructions; include execution, verification, and handoff criteria. Update it when facts or scope change, mark items complete only when supported by evidence, and audit it before declaring the task complete. Use unchecked or failed items to gauge process adherence and identify remaining work.
- Make work reproducible. Store the scripts, configuration files, data references, and evaluation commands needed to produce and verify each result. For each experiment, record the exact base models, dataset revisions or shard ranges, hyperparameters, and evaluation commands in its `README.md`.
- Keep the root `README.md` index up to date whenever an experiment is added or its status changes.
- Create temporary files and directories with system utilities (`mktemp`, `mktemp -d`), never hardcoded paths like `/tmp/foo.log`. Hardcoded paths serve stale artifacts from earlier runs and collide between concurrent runs.
- NEVER amend commits. Always create new commits unless told otherwise. No exceptions.
- NEVER rebase. Use merge commits to integrate changes unless forced to squash.

## Code

- Avoid private methods and functions (leading underscore names) in Python.
- Write comments only when they explain why an unintuitive decision was made or how something nontrivial works. Do not write comments that restate the code.
- Do not write defensive code. Let a program crash noisily rather than add silent fallbacks; a fallback hides the news that an assumption was wrong.

## Checks before committing

Review changed files for accuracy and ensure no sensitive information is present, then run:

```sh
git diff --check
git diff --cached --check
```

When touching `cd-jepa/`, run from the repository root (or from `cd-jepa/`):

```sh
uv run ruff check cd-jepa/src cd-jepa/tests
uv run ruff format --check cd-jepa/src cd-jepa/tests
uv run mypy cd-jepa/src cd-jepa/tests
uv run pytest -q cd-jepa/tests
```

When touching `med-jepa/`, run from the repository root:

```sh
uv run ruff check med-jepa/src med-jepa/tests
uv run ruff format --check med-jepa/src med-jepa/tests
uv run mypy med-jepa/src med-jepa/tests
uv run pytest -q med-jepa/tests
```

As new experiments and tooling are added, record their exact lint, format, type-check, and test commands here and run every applicable check before committing.
