"""Tests for the model inspection module."""

from src.inspection.inspector import TensorInfo, format_tensor_report


class TestFormatTensorReport:
    """Tests for the tensor report formatter."""

    def test_empty_tensors(self):
        result = format_tensor_report([])
        assert result == "No tensors found."

    def test_single_tensor(self):
        tensors = [
            TensorInfo(
                name="model.embed_tokens.weight",
                shape=[32000, 4096],
                dtype="torch.float16",
                file="model.safetensors",
            )
        ]
        result = format_tensor_report(tensors)
        assert "model.embed_tokens.weight" in result
        assert "[32000, 4096]" in result
        assert "torch.float16" in result
        assert "Total: 1 tensors" in result

    def test_multiple_tensors(self):
        tensors = [
            TensorInfo(name="layer.0.weight", shape=[4096, 4096], dtype="float16"),
            TensorInfo(name="layer.1.weight", shape=[4096, 4096], dtype="float16"),
        ]
        result = format_tensor_report(tensors)
        assert "Total: 2 tensors" in result
