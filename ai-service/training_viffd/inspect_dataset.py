import os
from pathlib import Path

DATASET_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")

def check_structure():
    print(f"Dataset root: {DATASET_ROOT}")
    if not DATASET_ROOT.exists():
        print("ERROR: Dataset root does not exist!")
        return

    root_entries = list(DATASET_ROOT.iterdir())
    print("\nRoot entries:")
    for e in sorted(root_entries):
        print(f"  {e.name} ({'dir' if e.is_dir() else 'file'})")

    train_dir = DATASET_ROOT / "Training Data"
    test_dir = DATASET_ROOT / "Testing Data"

    for name, d in [("Training Data", train_dir), ("Testing Data", test_dir)]:
        print(f"\n--- {name} ---")
        if not d.exists():
            print(f"ERROR: {d} does not exist!")
            continue
        
        entries = list(d.iterdir())
        files = [e for e in entries if e.is_file() and not e.name.startswith('.')]
        hidden = [e for e in entries if e.name.startswith('.')]
        dirs = [e for e in entries if e.is_dir()]
        
        print(f"Total entries: {len(entries)}")
        print(f"Visible files: {len(files)}")
        print(f"Hidden files: {[h.name for h in hidden]}")
        print(f"Subdirectories: {[sub.name for sub in dirs]}")
        
        exts = {}
        for f in files:
            ext = f.suffix
            exts[ext] = exts.get(ext, 0) + 1
        print(f"File extensions: {exts}")

        print(f"\nFile list ({len(files)} files):")
        for f in sorted(files, key=lambda x: x.name.lower()):
            print(f"  {f.name} ({f.stat().st_size} bytes)")

if __name__ == "__main__":
    check_structure()
