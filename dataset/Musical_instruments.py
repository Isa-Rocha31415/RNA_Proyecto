import kagglehub
from pathlib import Path

# Download latest version
path = kagglehub.dataset_download(
    path="soumendraprasad/musical-instruments-sound-dataset",
    output_dir=str(Path(__file__).resolve().parent)
)

print("Path to dataset files:", path)
