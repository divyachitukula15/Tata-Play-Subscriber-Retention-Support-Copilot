
import subprocess
import sys
from pathlib import Path

folder = Path(__file__).parent

scripts = [
    "kmeans.py",
    "profile.py",
    "models.py",
    "revenue.py"
]

for script in scripts:
    print(f"\n{'=' * 50}")
    print(f"Running {script}")
    print('=' * 50)

    subprocess.run(
        [sys.executable, str(folder / script)],
        check=True
    )

print("\nPart C completed successfully!")
