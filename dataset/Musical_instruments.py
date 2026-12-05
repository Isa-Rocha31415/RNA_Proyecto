import kagglehub
from pathlib import Path

output_dir = Path(__file__).resolve().parent / "data"

path = kagglehub.dataset_download(
    handle="soumendraprasad/musical-instruments-sound-dataset",
    output_dir=str(output_dir),
    force_download=True,
)

print("Path to dataset files:", path)