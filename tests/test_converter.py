"""Tests for the HF-to-GGUF conversion configuration and command building."""

import pytest

from src.conversion.converter import (
    ConversionConfig,
    HFToGGUFConverter,
    SUPPORTED_OUTPUT_TYPES,
)


class TestConversionConfig:
    """Tests for ConversionConfig validation."""

    def test_default_config(self):
        config = ConversionConfig(model_path="/tmp/test-model")
        assert config.output_type == "f16"
        assert config.remote is False
        assert config.vocab_only is False

    def test_all_output_types_accepted(self):
        for ot in SUPPORTED_OUTPUT_TYPES:
            config = ConversionConfig(model_path="/tmp/test", output_type=ot)
            converter = HFToGGUFConverter(config)
            assert converter.config.output_type == ot

    def test_invalid_output_type_rejected(self):
        config = ConversionConfig(model_path="/tmp/test", output_type="invalid")
        with pytest.raises(ValueError, match="Unsupported output_type"):
            HFToGGUFConverter(config)

    def test_empty_model_path_rejected(self):
        config = ConversionConfig(model_path="")
        with pytest.raises(ValueError, match="model_path is required"):
            HFToGGUFConverter(config)


class TestCommandBuilding:
    """Tests for subprocess command construction."""

    def _make_converter(self, **kwargs) -> HFToGGUFConverter:
        defaults = {"model_path": "/tmp/test-model"}
        defaults.update(kwargs)
        return HFToGGUFConverter(ConversionConfig(**defaults))

    def test_basic_command(self, tmp_path):
        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()
        converter = self._make_converter(llama_cpp_dir=str(tmp_path))
        cmd = converter._build_command(script)
        assert str(script) in cmd
        assert "--outtype" in cmd
        assert "f16" in cmd
        assert "/tmp/test-model" in cmd

    def test_remote_flag(self, tmp_path):
        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()
        converter = self._make_converter(
            remote=True, llama_cpp_dir=str(tmp_path)
        )
        cmd = converter._build_command(script)
        assert "--remote" in cmd

    def test_vocab_only_flag(self, tmp_path):
        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()
        converter = self._make_converter(
            vocab_only=True, llama_cpp_dir=str(tmp_path)
        )
        cmd = converter._build_command(script)
        assert "--vocab-only" in cmd

    def test_split_options(self, tmp_path):
        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()
        converter = self._make_converter(
            split_max_tensors=128,
            split_max_size="4G",
            llama_cpp_dir=str(tmp_path),
        )
        cmd = converter._build_command(script)
        assert "--split-max-tensors" in cmd
        assert "128" in cmd
        assert "--split-max-size" in cmd
        assert "4G" in cmd

    def test_script_not_found_raises(self):
        converter = self._make_converter(
            llama_cpp_dir="/nonexistent/path"
        )
        with pytest.raises(FileNotFoundError):
            converter._locate_script()
