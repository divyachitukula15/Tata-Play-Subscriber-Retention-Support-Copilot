from pathlib import Path
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
PART_A_DIR = BASE_DIR / "part_a"

scripts = [
    BASE_DIR / "generate_data.py",
    PART_A_DIR / "audit_data.py",
    PART_A_DIR / "clean_data.py",
    PART_A_DIR / "database.py",
    PART_A_DIR / "run_queries.py",
]

for script in scripts:
    print("\n" + "=" * 50)
    print(f"Running {script.name}")
    print("=" * 50)

    subprocess.run(
        [sys.executable, str(script)],
        cwd=BASE_DIR,
        check=True
    )

print("\nPart A completed successfully!")
