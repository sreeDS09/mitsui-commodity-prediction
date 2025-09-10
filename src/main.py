# File: /kaggle-competition-project/kaggle-competition-project/src/main.py

import os
from utils.kaggle_api import download_dataset, list_competitions

def main():
    # Authenticate using kaggle.json
    if not os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")):
        print("kaggle.json file not found. Please upload it to ~/.kaggle/")
        return

    # List available competitions
    competitions = list_competitions()
    print("Available Competitions:")
    for competition in competitions:
        print(f"- {competition['title']} (ID: {competition['id']})")

    # Example: Download a specific dataset for a competition
    dataset_name = input("Enter the dataset name to download (e.g., 'zillow/zecon'): ")
    download_dataset(dataset_name)

if __name__ == "__main__":
    main()