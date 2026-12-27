"""Unit tests for the GGUF conversion."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from bruno.config import Settings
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


@pytest.mark.parametrize("works", [["Q4_K_M", "Q8_0"], ["Q8_0"], []])
def test_error_if_no_file_could_be_quantized(tmp_path, monkeypatch, works):
    """The F16 file is kept, so that it does not have to be made again."""
    monkeypatch.setattr("sys.argv", ["bruno"])
    f16 = tmp_path / "model-F16.gguf"

    def quantize(input_gguf, output_gguf, quant_type, imatrix):
        if quant_type not in works:
            raise FileNotFoundError("llama-quantize binary not found")
        return output_gguf

    settings = Settings(
        model="org/tiny",
        gguf_output_dir=str(tmp_path),
        gguf_imatrix=False,
        gguf_quantizations=["Q4_K_M", "Q8_0"],
    )
    with (
        patch.object(
            gguf_conversion,
            "convert_to_gguf_f16",
            side_effect=lambda _, path: Path(path).touch(),
        ),
        patch.object(gguf_conversion, "quantize_gguf", side_effect=quantize),
        patch.object(gguf_conversion, "ProcessPoolExecutor", ThreadPoolExecutor),
    ):
        if works:
            files = gguf_conversion.convert_and_quantize("model", settings)
            assert len(files) == len(works)
            assert not f16.exists()
        else:
            with pytest.raises(RuntimeError, match="No file could be quantized"):
                gguf_conversion.convert_and_quantize("model", settings)
            assert f16.exists()
