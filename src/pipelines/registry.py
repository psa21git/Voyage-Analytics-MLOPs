import mlflow
from mlflow.client import MlflowClient
import os

def register_and_promote_model(model_name, run_id, metric_name, higher_is_better=False):
    """
    Registers a model in MLflow registry and promotes it to 'Production'
    if it performs better than the existing 'Production' version.
    """
    client = MlflowClient()
    print(f"Checking model registry for '{model_name}'...")
    
    # Create registered model if it doesn't exist
    try:
        client.create_registered_model(model_name)
        print(f"Created registered model: {model_name}")
    except Exception:
        # Already exists
        pass
        
    # Register new version
    model_uri = f"runs:/{run_id}/{model_name}"
    print(f"Registering model from URI: {model_uri}")
    model_version = mlflow.register_model(model_uri, model_name)
    
    # Check if a Production version already exists
    try:
        latest_prod_versions = client.get_latest_versions(model_name, stages=["Production"])
    except Exception:
        latest_prod_versions = []
        
    if not latest_prod_versions:
        print(f"No current Production version for '{model_name}'. Promoting new version {model_version.version} to Production.")
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Production",
            archive_existing_versions=True
        )
        return model_version.version, "Production"
        
    # If Production version exists, compare metrics
    prod_version = latest_prod_versions[0]
    prod_run = client.get_run(prod_version.run_id)
    prod_metric = prod_run.data.metrics.get(metric_name)
    
    new_run = client.get_run(run_id)
    new_metric = new_run.data.metrics.get(metric_name)
    
    print(f"Comparing performance on metric '{metric_name}':")
    print(f"Current Production (Version {prod_version.version}): {prod_metric}")
    print(f"New Candidate (Version {model_version.version}): {new_metric}")
    
    if prod_metric is None:
        should_promote = True
    elif higher_is_better:
        should_promote = new_metric > prod_metric
    else:
        should_promote = new_metric < prod_metric
        
    if should_promote:
        print(f"New candidate performs better! Promoting version {model_version.version} to Production.")
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Production",
            archive_existing_versions=True
        )
        return model_version.version, "Production"
    else:
        print(f"New candidate does not perform better. Transitioning version {model_version.version} to Staging.")
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging",
            archive_existing_versions=False
        )
        return model_version.version, "Staging"

if __name__ == "__main__":
    # Test script locally (mock params)
    print("Model Registry helper is ready.")
