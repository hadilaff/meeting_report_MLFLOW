import mlflow
import os
from typing import Dict, Any, Optional

class MLflowLogger:
    def __init__(self, tracking_uri: str = "http://127.0.0.1:5000"):
        self.tracking_uri = tracking_uri
        
        # Set URI if provided (it creates the default local directory if it fails to connect to a remote server)
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
        except Exception:
            pass
            
    def set_experiment(self, experiment_name: str):
        mlflow.set_experiment(experiment_name)
        
    def start_run(self, run_name: Optional[str] = None):
        return mlflow.start_run(run_name=run_name)
        
    def log_params(self, params: Dict[str, Any]):
        mlflow.log_params(params)
        
    def log_metrics(self, metrics: Dict[str, float]):
        mlflow.log_metrics(metrics)
        
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        if os.path.exists(local_path):
            mlflow.log_artifact(local_path, artifact_path)

# Initialize standard loggers
report_logger = MLflowLogger()
support_logger = MLflowLogger()
