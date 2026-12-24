"""Unit tests for the GGUF conversion."""

from bruno.phases import gguf_conversion


def test_llama_cpp_is_found_in_the_current_folder(tmp_path, monkeypatch):
    """bruno looks where the clone command puts llama.cpp."""
    binary = tmp_path / "tools" / "llama.cpp" / "llama-quantize"
    binary.parent.mkdir(parents=True)
    binary.touch()
    monkeypatch.chdir(tmp_path)
    assert gguf_conversion.find_quantize_binary().resolve() == binary.resolve()


def test_model_card_lists_calibrated_file(tmp_path):
    """The table has the type of the file and no gap after its header."""
    file = tmp_path / "Model-Q4_K_M-imat.gguf"
    file.touch()
    card = gguf_conversion.generate_gguf_readme("user/repo", "Model", [file])
    assert ":------- |\n| Q4_K_M | Model-Q4_K_M-imat.gguf |" in card
