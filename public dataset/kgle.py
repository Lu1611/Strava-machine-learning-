import kagglehub

# Download latest version
path = kagglehub.dataset_download("jairusmartinez/strava-activity-data")

print("Path to dataset files:", path)