#!/usr/bin/env python3
"""
Script to compress CSV/JSON/JSONL files larger than 99MB in a directory recursively.
Usage: python compress_large_files.py <directory_path>
"""

import gzip
import os
import shutil
import sys
from pathlib import Path


def get_file_size_mb(filepath):
    """Get file size in MB."""
    return os.path.getsize(filepath) / (1024 * 1024)


def compress_file(filepath):
    """Compress a file using gzip."""
    compressed_path = filepath + ".gz"

    # Skip if already compressed
    if os.path.exists(compressed_path):
        print(f"Skipping {filepath} - compressed version already exists")
        return False

    try:
        with open(filepath, "rb") as f_in:
            with gzip.open(compressed_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

        # Verify compression worked and remove original
        if os.path.exists(compressed_path) and os.path.getsize(compressed_path) > 0:
            os.remove(filepath)
            print(f"Compressed and removed: {filepath}")
            return True
        else:
            print(f"ERROR: Compression failed for {filepath}")
            if os.path.exists(compressed_path):
                os.remove(compressed_path)
            return False

    except Exception as e:
        print(f"Error compressing {filepath}: {e}")
        if os.path.exists(compressed_path):
            os.remove(compressed_path)
        return False


def main():
    if len(sys.argv) != 2:
        print("Usage: python compress_large_files.py <directory_path>")
        sys.exit(1)

    directory = sys.argv[1]

    if not os.path.isdir(directory):
        print(f"ERROR: {directory} is not a valid directory")
        sys.exit(1)

    # Target file extensions
    target_extensions = {".csv", ".json", ".jsonl"}

    compressed_count = 0
    total_size_before = 0
    total_size_after = 0

    print(f"Scanning directory: {directory}")
    print("Looking for CSV/JSON/JSONL files larger than 99MB...")

    # Walk through directory recursively
    for root, dirs, files in os.walk(directory):
        for file in files:
            filepath = os.path.join(root, file)

            # Check if file has target extension
            if Path(file).suffix.lower() in target_extensions:
                try:
                    size_mb = get_file_size_mb(filepath)

                    if size_mb > 99:
                        print(f"Found large file: {filepath} ({size_mb:.1f} MB)")
                        total_size_before += size_mb

                        if compress_file(filepath):
                            compressed_count += 1
                            # Get compressed size
                            compressed_path = filepath + ".gz"
                            if os.path.exists(compressed_path):
                                compressed_size_mb = get_file_size_mb(compressed_path)
                                total_size_after += compressed_size_mb
                                print(
                                    f"  -> Compressed to {compressed_size_mb:.1f} MB ({(1 - compressed_size_mb / size_mb) * 100:.1f}% reduction)"
                                )

                except OSError as e:
                    print(f"Error accessing {filepath}: {e}")

    print("\nSummary:")
    print(f"Files compressed: {compressed_count}")
    if total_size_before > 0:
        print(f"Total size before: {total_size_before:.1f} MB")
        print(f"Total size after: {total_size_after:.1f} MB")
        print(
            f"Total space saved: {total_size_before - total_size_after:.1f} MB ({(1 - total_size_after / total_size_before) * 100:.1f}% reduction)"
        )


if __name__ == "__main__":
    main()
