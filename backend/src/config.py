import yaml
import os
from typing import Any

class SystemConfig:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        self.config = self.load_config()
        self._validate_config()

    def load_config(self):
        """Load the config file."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found at {self.config_path}")
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def _validate_config(self):
        """Validate the config file."""
        if not self.config:
            raise ValueError("Config file is not loaded")
        if not self.config.get("data"):
            raise ValueError("Data section is not present in the config file")
        if not self.config.get("transcription"):
            raise ValueError("Transcription section is not present in the config file")
        if not self.config.get("data_split"):
            raise ValueError("Data split section is not present in the config file")
        if not self.config.get("model"):
            raise ValueError("Model section is not present in the config file")
        if not self.config.get("output"):
            raise ValueError("Output section is not present in the config file")
        if not self.config.get("evaluation"):
            raise ValueError("Evaluation section is not present in the config file")

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'model.classifier_type')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value