import sys
from pathlib import Path
import pytest


class TestInfrastructureValidation:
    """Validation tests to ensure the testing infrastructure is properly set up."""
    
    def test_pytest_is_working(self):
        """Verify pytest is installed and working."""
        assert True, "Basic pytest assertion should work"
    
    def test_project_structure_exists(self):
        """Verify the project structure is correctly set up."""
        project_root = Path(__file__).parent.parent
        
        assert project_root.exists(), "Project root should exist"
        assert (project_root / "src").exists(), "src directory should exist"
        assert (project_root / "tests").exists(), "tests directory should exist"
        assert (project_root / "pyproject.toml").exists(), "pyproject.toml should exist"
    
    def test_source_module_importable(self):
        """Verify the source modules can be imported."""
        try:
            import src
            assert src is not None
        except ImportError:
            pytest.fail("Unable to import src module")
    
    def test_fixtures_available(self, temp_dir, mock_config):
        """Verify pytest fixtures are available and working."""
        assert temp_dir.exists(), "Temp directory fixture should provide existing path"
        assert isinstance(mock_config, dict), "Mock config should be a dictionary"
        assert "debug" in mock_config, "Mock config should contain expected keys"
    
    @pytest.mark.unit
    def test_unit_marker_works(self):
        """Verify unit test marker is properly configured."""
        assert True, "Unit marker should be available"
    
    @pytest.mark.integration
    def test_integration_marker_works(self):
        """Verify integration test marker is properly configured."""
        assert True, "Integration marker should be available"
    
    @pytest.mark.slow
    def test_slow_marker_works(self):
        """Verify slow test marker is properly configured."""
        assert True, "Slow marker should be available"
    
    def test_coverage_configuration(self):
        """Verify coverage is properly configured."""
        import coverage
        assert coverage is not None, "Coverage module should be importable"
    
    def test_mock_utilities_available(self):
        """Verify mocking utilities are available."""
        from unittest.mock import Mock, patch
        
        mock_obj = Mock()
        mock_obj.test_method.return_value = "test"
        
        assert mock_obj.test_method() == "test", "Mock should work as expected"
    
    def test_temp_file_fixture(self, temp_file):
        """Verify temp file fixture works correctly."""
        assert temp_file.exists(), "Temp file should exist"
        assert temp_file.read_text() == "test content", "Temp file should contain expected content"
    
    def test_environment_variables_fixture(self, environment_variables):
        """Verify environment variables fixture works."""
        import os
        assert os.environ.get("TEST_ENV") == "testing", "Test environment variable should be set"
        assert os.environ.get("DEBUG") == "1", "Debug environment variable should be set"


class TestDirectoryStructure:
    """Tests to validate the testing directory structure."""
    
    def test_test_directories_exist(self):
        """Verify all test directories are properly created."""
        test_root = Path(__file__).parent
        
        assert (test_root / "unit").exists(), "Unit test directory should exist"
        assert (test_root / "integration").exists(), "Integration test directory should exist"
        assert (test_root / "conftest.py").exists(), "conftest.py should exist"
    
    def test_init_files_present(self):
        """Verify __init__.py files are present in test directories."""
        test_root = Path(__file__).parent
        
        assert (test_root / "__init__.py").exists(), "tests/__init__.py should exist"
        assert (test_root / "unit" / "__init__.py").exists(), "tests/unit/__init__.py should exist"
        assert (test_root / "integration" / "__init__.py").exists(), "tests/integration/__init__.py should exist"


def test_standalone_function():
    """A standalone test function to verify pytest discovers functions outside classes."""
    result = 2 + 2
    assert result == 4, "Basic arithmetic should work"


@pytest.mark.parametrize("input_val,expected", [
    (1, 2),
    (2, 4),
    (3, 6),
    (4, 8),
])
def test_parametrized_test(input_val, expected):
    """Verify parametrized tests work correctly."""
    result = input_val * 2
    assert result == expected, f"Doubling {input_val} should give {expected}"