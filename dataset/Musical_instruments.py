import kagglehub
from pathlib import Path

# Download latest version
path = kagglehub.dataset_download(
    handle="soumendraprasad/musical-instruments-sound-dataset",
    output_dir=str(Path(__file__).resolve().parent) + "/data"
)

print("Path to dataset files:", path)
