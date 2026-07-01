from llmfit.benchmark.runner import parse_tokens_per_second


def test_parse_tokens_per_second_from_llama_cpp_output() -> None:
    output = "llama_print_timings: eval time = 3000 ms / 128 runs (23.42 tokens per second)"

    assert parse_tokens_per_second(output) == 23.42


def test_parse_tokens_per_second_returns_none_when_missing() -> None:
    assert parse_tokens_per_second("no timing here") is None
