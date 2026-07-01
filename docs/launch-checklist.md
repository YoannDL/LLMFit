# Launch Checklist

Use this before making the repository public or sharing it with a wider community.

## Repository Profile

- [ ] Set GitHub About text to: `Find the best local GGUF LLM your PC can actually run.`
- [ ] Add topics: `llm`, `local-llm`, `gguf`, `llama-cpp`, `huggingface`, `model-recommendation`, `ai-tools`, `cli`, `python`.
- [ ] Enable issues.
- [ ] Enable discussions when there is enough community traffic to justify them.
- [ ] Add a social preview image after the visual identity is settled.

## README

- [ ] Keep the first screen focused on the promise and `llmfit start`.
- [ ] Add a short terminal GIF or screenshot once output stabilizes.
- [ ] Keep install instructions accurate for the current release channel.
- [ ] Keep limitations visible and honest.
- [ ] Link to contribution, command, architecture, and plan docs.

## First Issues

Create small, contributor-friendly issues for:

- [ ] Windows hardware probe fixture.
- [ ] Linux hardware probe fixture.
- [ ] macOS hardware probe fixture.
- [ ] GGUF filename parsing edge case.
- [ ] Bad recommendation report with real command output.
- [ ] llama.cpp setup troubleshooting note.
- [ ] README screenshot/GIF capture.

## Release Readiness

- [ ] `python -m pytest`
- [ ] `python -m ruff check .`
- [ ] `python -m ruff format --check .`
- [ ] Verify `llmfit check`.
- [ ] Verify `llmfit find --max-results 5`.
- [ ] Verify `llmfit show 1`.
- [ ] Verify `llmfit status`.
- [ ] Confirm no large model files are committed.
- [ ] Confirm no credentials, tokens, or local machine identifiers are committed.

## Community Loop

- [ ] Ask early users to paste `llmfit check` plus bad recommendations into the recommendation issue template.
- [ ] Label approachable work as `good first issue`.
- [ ] Label estimator and ranking work as `recommendation`.
- [ ] Convert repeated support questions into docs.
- [ ] Keep roadmap items tied to real user pain.
