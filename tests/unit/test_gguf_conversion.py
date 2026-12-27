"""Unit tests for the GGUF conversion."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


@pytest.fixture
def convert(tmp_path, monkeypatch):
    """Convert to the wanted types and return the result and the F16 file."""
    monkeypatch.setattr("sys.argv", ["bruno"])

    def convert(wanted, broken=(), cleanup=True):
        def quantize(input_gguf, output_gguf, quant_type, imatrix):
            if quant_type in broken or input_gguf == output_gguf:
                raise RuntimeError("cannot quantize")
            return output_gguf

        folder = tmp_path / "out[v1]"
        settings = Settings(
            model="org/tiny",
            gguf_output_dir=str(folder),
            gguf_imatrix=False,
            gguf_cleanup_f16=cleanup,
            gguf_quantizations=wanted,
        )
        monkeypatch.setattr(
            gguf_conversion,
            "convert_to_gguf_f16",
            lambda _, path: Path(path).touch(),
        )
        monkeypatch.setattr(gguf_conversion, "quantize_gguf", quantize)
        monkeypatch.setattr(gguf_conversion, "ProcessPoolExecutor", ThreadPoolExecutor)
        try:
            files, failed = gguf_conversion.convert_and_quantize("model", settings)
        except RuntimeError as error:
            files, failed = [], str(error)
        names = sorted(file.name for file in files)
        return names, failed, folder / "model-F16.gguf"

    return convert


@pytest.mark.parametrize("cleanup", [True, False])
@pytest.mark.parametrize("broken", [[], ["Q4_K_M"]])
def test_files_that_could_not_be_quantized(convert, capsys, broken, cleanup):
    """If a file is missing, the F16 file is kept to make it from."""
    names, failed, f16 = convert(["Q4_K_M", "Q8_0"], broken, cleanup)
    made = [] if cleanup else ["model-F16.gguf"]
    made += [] if broken else ["model-Q4_K_M.gguf"]
    assert names == [*made, "model-Q8_0.gguf"]
    assert failed == broken
    assert f16.exists() is (bool(broken) or not cleanup)
    output = capsys.readouterr().out.replace("\n", "")
    assert (f"Kept {f16} to make" in output) is (bool(broken) and cleanup)


def test_error_if_no_file_could_be_quantized(convert):
    """The F16 file is kept, so that it does not have to be made again."""
    names, failed, f16 = convert(["Q4_K_M", "Q8_0"], ["Q4_K_M", "Q8_0"])
    assert not names
    assert "No file could be quantized" in failed
    assert f16.exists()


@pytest.mark.parametrize("others", [[], ["Q8_0"]])
def test_f16_file_that_was_asked_for(convert, others):
    """It is already there, and is not deleted."""
    names, failed, f16 = convert(["F16", *others])
    assert names == [f"model-{quant_type}.gguf" for quant_type in ["F16", *others]]
    assert not failed
    assert f16.exists()
