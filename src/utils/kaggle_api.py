def download_dataset(dataset_name):
    import os
    import subprocess

    # Ensure the Kaggle directory exists
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)

    # Download the dataset using the Kaggle API
    command = f"kaggle datasets download -d {dataset_name}"
    subprocess.run(command, shell=True, check=True)

def list_competitions():
    import subprocess
    import json

    # List competitions using the Kaggle API
    command = "kaggle competitions list"
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    # Parse the output to JSON format
    competitions = []
    for line in result.stdout.splitlines()[1:]:  # Skip the header
        parts = line.split()
        if len(parts) > 0:
            competitions.append({
                "Competition": parts[0],
                "Title": " ".join(parts[1:-1]),
                "Reward": parts[-1]
            })
    
    return competitions