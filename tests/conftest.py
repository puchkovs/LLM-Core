import pytest
import torch

from llm_core.config import ModelConfig, TrainingConfig
from llm_core.data import PreparationConfig, prepare_data


@pytest.fixture(scope="session", autouse=True)
def bounded_cpu_threads():
    """Bound CPU test work without changing library runtime defaults."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def training_setup(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("A quiet robot reads a blue map beside the river.\n" * 35)
    prepared = prepare_data(
        [source], tmp_path / "data", PreparationConfig(vocab_size=257, context_length=8)
    )
    model = ModelConfig(
        vocab_size=257, context_length=8, embedding_dim=16, num_layers=1, num_heads=2, batch_size=2
    )
    training = TrainingConfig(
        batch_size=2,
        max_steps=8,
        cpu_threads=1,
        validation_interval=2,
        checkpoint_interval=2,
        dataset_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path / "run"),
    )
    return model, training, prepared
