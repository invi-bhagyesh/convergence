#!/usr/bin/env python3
"""
Script to decompress all compressed CSV/JSON/JSONL files in a directory recursively.
Usage: python decompress_files.py <directory_path>
"""

import gzip
import os
import shutil
import sys
from pathlib import Path


def decompress_file(compressed_filepath):
    """Decompress a gzipped file."""
    # Remove .gz extension to get original filename
    if not compressed_filepath.endswith(".gz"):
        return False

    original_filepath = compressed_filepath[:-3]

    # Skip if original already exists
    if os.path.exists(original_filepath):
        print(f"Skipping {compressed_filepath} - original file already exists")
        return False

    try:
        with gzip.open(compressed_filepath, "rb") as f_in:
            with open(original_filepath, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

        # Verify decompression worked and remove compressed file
        if os.path.exists(original_filepath) and os.path.getsize(original_filepath) > 0:
            os.remove(compressed_filepath)
            print(f"Decompressed and removed: {compressed_filepath}")
            return True
        else:
            print(f"ERROR: Decompression failed for {compressed_filepath}")
            if os.path.exists(original_filepath):
                os.remove(original_filepath)
            return False

    except Exception as e:
        print(f"Error decompressing {compressed_filepath}: {e}")
        if os.path.exists(original_filepath):
            os.remove(original_filepath)
        return False


def get_file_size_mb(filepath):
    """Get file size in MB."""
    return os.path.getsize(filepath) / (1024 * 1024)


def main():
    if len(sys.argv) != 2:
        print("Usage: python decompress_files.py <directory_path>")
        sys.exit(1)

    directory = sys.argv[1]

    if not os.path.isdir(directory):
        print(f"ERROR: {directory} is not a valid directory")
        sys.exit(1)

    # Target file extensions (compressed versions)
    target_extensions = {".csv.gz", ".json.gz", ".jsonl.gz"}

    decompressed_count = 0
    total_size_before = 0
    total_size_after = 0

    print(f"Scanning directory: {directory}")
    print("Looking for compressed CSV/JSON/JSONL files (.gz)...")

    # Walk through directory recursively
    for root, dirs, files in os.walk(directory):
        for file in files:
            filepath = os.path.join(root, file)

            # Check if file is a compressed target file
            file_lower = file.lower()
            if any(file_lower.endswith(ext) for ext in target_extensions):
                try:
                    size_mb = get_file_size_mb(filepath)
                    print(f"Found compressed file: {filepath} ({size_mb:.1f} MB)")
                    total_size_before += size_mb

                    if decompress_file(filepath):
                        decompressed_count += 1
                        # Get decompressed size
                        original_filepath = filepath[:-3]
                        if os.path.exists(original_filepath):
                            decompressed_size_mb = get_file_size_mb(original_filepath)
                            total_size_after += decompressed_size_mb
                            print(
                                f"  -> Decompressed to {decompressed_size_mb:.1f} MB ({(decompressed_size_mb / size_mb):.1f}x expansion)"
                            )

                except OSError as e:
                    print(f"Error accessing {filepath}: {e}")

    print("\nSummary:")
    print(f"Files decompressed: {decompressed_count}")
    if total_size_before > 0:
        print(f"Total compressed size: {total_size_before:.1f} MB")
        print(f"Total decompressed size: {total_size_after:.1f} MB")
        print(
            f"Total expansion: {total_size_after - total_size_before:.1f} MB ({(total_size_after / total_size_before):.1f}x)"
        )


if __name__ == "__main__":
    main()
