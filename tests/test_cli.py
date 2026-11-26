import json
import subprocess
import sys
from pathlib import Path

import pytest

from llm_core.cli import main
from llm_core.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def test_model_info(capsys):
    assert main(["model-info", "--config", str(ROOT / "configs/micro.json")]) == 0
    assert json.loads(capsys.readouterr().out)["expected_parameters"] == 136960


def test_missing_file(capsys):
    assert main(["model-info", "--config", "/nonexistent-llm_core-config.json"]) == 2
    assert "llm-core:" in capsys.readouterr().err


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "llm_core", "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "0.1.0.dev0"


def test_tokenizer_cli_round_trip_preserves_crlf_nul_and_unicode(tmp_path, capsys):
    source = tmp_path / "train.txt"
    content = "Hello\r\nПривет\x00😀\nHello".encode()
    source.write_bytes(content)
    tokenizer = tmp_path / "artifacts/tokenizer.json"
    ids = tmp_path / "outputs/ids.json"
    restored = tmp_path / "outputs/restored.txt"
    assert (
        main(
            [
                "tokenizer",
                "train",
                "--input",
                str(source),
                "--vocab-size",
                "512",
                "--output",
                str(tokenizer),
            ]
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["vocab_size"] < 512
    assert (
        main(
            [
                "tokenizer",
                "encode",
                "--tokenizer",
                str(tokenizer),
                "--input",
                str(source),
                "--add-eod",
                "--output",
                str(ids),
            ]
        )
        == 0
    )
    assert json.loads(ids.read_text())[-1] == 256
    assert (
        main(
            [
                "tokenizer",
                "decode",
                "--tokenizer",
                str(tokenizer),
                "--input",
                str(ids),
                "--output",
                str(restored),
            ]
        )
        == 0
    )
    assert restored.read_bytes() == content


def test_tokenizer_cli_text_stdout(tmp_path, capsys):
    path = tmp_path / "tokenizer.json"
    ByteBPETokenizer().save(path)
    assert main(["tokenizer", "encode", "--tokenizer", str(path), "--text", "abc"]) == 0
    ids = capsys.readouterr().out
    assert json.loads(ids) == [97, 98, 99]
    assert main(["tokenizer", "decode", "--tokenizer", str(path), "--ids", ids]) == 0
    assert capsys.readouterr().out == "abc"


def test_tokenizer_cli_multiple_documents(tmp_path, capsys):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a")
    b.write_text("b")
    output = tmp_path / "tokenizer.json"
    assert (
        main(["tokenizer", "train", "--input", str(a), "--input", str(b), "--output", str(output)])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["vocab_size"] == 257


@pytest.mark.parametrize("ids", ["{}", "null", "[true]", "[-1]", "[257]", "not-json"])
def test_tokenizer_cli_invalid_ids(tmp_path, capsys, ids):
    path = tmp_path / "tokenizer.json"
    ByteBPETokenizer().save(path)
    assert main(["tokenizer", "decode", "--tokenizer", str(path), "--ids", ids]) == 2
    assert "llm-core:" in capsys.readouterr().err


def test_tokenizer_cli_invalid_utf8_is_actionable(tmp_path, capsys):
    path = tmp_path / "tokenizer.json"
    ByteBPETokenizer().save(path)
    assert main(["tokenizer", "decode", "--tokenizer", str(path), "--ids", "[240]"]) == 2
    assert "decode" in capsys.readouterr().err
    assert (
        main(
            [
                "tokenizer",
                "decode",
                "--tokenizer",
                str(path),
                "--ids",
                "[240]",
                "--errors",
                "replace",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == "�"


def test_tokenizer_cli_does_not_import_torch():
    code = "from llm_core.cli import main; import sys; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "args",
    [
        ["train"],
        ["encode", "--tokenizer", "x"],
        ["decode", "--tokenizer", "x"],
        ["encode", "--tokenizer", "x", "--text", "a", "--input", "b"],
    ],
)
def test_cli_missing_or_conflicting_arguments(args):
    with pytest.raises(SystemExit) as result:
        main(["tokenizer", *args])
    assert result.value.code == 2
