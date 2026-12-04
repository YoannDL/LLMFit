from llmfit.models.gguf import parse_gguf_file


def test_parse_gguf_file_extracts_quantization_and_parameters() -> None:
    model = parse_gguf_file(
        repo_id="TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
        filename="mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        size_bytes=4_200_000_000,
        downloads=123_456,
    )

    assert model.repo_id == "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
    assert model.filename == "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    assert model.quantization == "Q4_K_M"
    assert model.parameter_count_b == 7.0
    assert model.family == "mistral"
    assert model.downloads == 123_456
    assert (
        model.model_id
        == "TheBloke/Mistral-7B-Instruct-v0.2-GGUF:mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    )


def test_parse_gguf_file_handles_unknown_metadata() -> None:
    model = parse_gguf_file(
        repo_id="example/custom-gguf",
        filename="custom-model.gguf",
        size_bytes=2_000_000_000,
    )

    assert model.quantization == "unknown"
    assert model.parameter_count_b is None
    assert model.family == "custom"
    assert model.downloads is None
