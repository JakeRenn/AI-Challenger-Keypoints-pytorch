import os
import sys
import tempfile
from pathlib import Path
from typing import Generator, Any, Dict
import pytest
from unittest.mock import Mock, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_file(temp_dir: Path) -> Generator[Path, None, None]:
    """Provide a temporary file for testing."""
    temp_file = temp_dir / "test_file.txt"
    temp_file.write_text("test content")
    yield temp_file
    if temp_file.exists():
        temp_file.unlink()


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Provide a mock configuration dictionary."""
    return {
        "debug": True,
        "batch_size": 32,
        "learning_rate": 0.001,
        "epochs": 10,
        "model_type": "test_model",
        "data_path": "/mock/data/path",
        "output_path": "/mock/output/path",
    }


@pytest.fixture
def mock_dataset() -> Mock:
    """Provide a mock dataset object."""
    dataset = Mock()
    dataset.load = MagicMock(return_value=True)
    dataset.get_batch = MagicMock(return_value=(Mock(), Mock()))
    dataset.size = 1000
    dataset.num_classes = 10
    return dataset


@pytest.fixture
def mock_model() -> Mock:
    """Provide a mock model object."""
    model = Mock()
    model.forward = MagicMock(return_value=Mock())
    model.backward = MagicMock()
    model.train = MagicMock()
    model.eval = MagicMock()
    model.save = MagicMock(return_value=True)
    model.load = MagicMock(return_value=True)
    return model


@pytest.fixture
def sample_image_data() -> Dict[str, Any]:
    """Provide sample image data for testing."""
    return {
        "width": 640,
        "height": 480,
        "channels": 3,
        "format": "RGB",
        "path": "/mock/image/path.jpg",
    }


@pytest.fixture
def environment_variables() -> Generator[None, None, None]:
    """Temporarily set environment variables for testing."""
    original_env = os.environ.copy()
    
    os.environ["TEST_ENV"] = "testing"
    os.environ["DEBUG"] = "1"
    
    yield
    
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset any singleton instances between tests."""
    yield
    

@pytest.fixture
def mock_file_system(monkeypatch) -> Dict[str, str]:
    """Mock file system operations."""
    fake_fs = {}
    
    def mock_open(path, mode="r", *args, **kwargs):
        if "r" in mode:
            if path not in fake_fs:
                raise FileNotFoundError(f"No such file: {path}")
            from io import StringIO
            return StringIO(fake_fs[path])
        elif "w" in mode:
            from io import StringIO
            stream = StringIO()
            original_close = stream.close
            def close():
                fake_fs[path] = stream.getvalue()
                original_close()
            stream.close = close
            return stream
    
    monkeypatch.setattr("builtins.open", mock_open)
    return fake_fs


@pytest.fixture
def capture_logs() -> Generator[list, None, None]:
    """Capture log messages for testing."""
    import logging
    
    logs = []
    
    class TestHandler(logging.Handler):
        def emit(self, record):
            logs.append({
                "level": record.levelname,
                "message": record.getMessage(),
                "module": record.module,
            })
    
    handler = TestHandler()
    handler.setLevel(logging.DEBUG)
    
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    
    yield logs
    
    root_logger.removeHandler(handler)


def pytest_configure(config):
    """Configure pytest with custom settings."""
    config.addinivalue_line(
        "markers", "unit: Mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: Mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: Mark test as slow running"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on location."""
    for item in items:
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)