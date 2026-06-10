import config


def test_validate_config():
    config.validate_config()


def test_paths_exist_or_can_be_created(tmp_path):
    # Use temporary directories to validate path creation logic without modifying project data
    config.MODELS_DIR = tmp_path / "models"
    config.OUTPUT_DIR = tmp_path / "outputs"
    config.LOGS_DIR = tmp_path / "logs"
    config.DATA_DIR = tmp_path / "data"
    config.TRAIN_DIR = config.DATA_DIR / "FER" / "train"
    config.TEST_DIR = config.DATA_DIR / "FER" / "test"

    config.validate_paths()
    assert config.MODELS_DIR.exists()
    assert config.OUTPUT_DIR.exists()
    assert config.LOGS_DIR.exists()
    assert config.DATA_DIR.exists()
