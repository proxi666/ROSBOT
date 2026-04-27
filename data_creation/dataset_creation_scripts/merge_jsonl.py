import argparse
import json
from pathlib import Path


def merge_jsonl_files(input_dir: Path, output_filename: str = "merged_data.jsonl") -> Path | None:
    """
    Merges all JSONL files from a directory into a single file.

    Args:
        input_dir: Directory containing JSONL files
        output_filename: Name of the merged output file
    """

    input_path = input_dir.expanduser().resolve()
    output_path = input_path / output_filename

    if not input_path.exists():
        print(f"Error: directory does not exist: {input_path}")
        return None

    jsonl_files = list(input_path.glob("*.jsonl"))
    jsonl_files = [f for f in jsonl_files if f.name != output_filename]

    if not jsonl_files:
        print(f"No JSONL files found in {input_path}")
        return None

    print(f"Found {len(jsonl_files)} JSONL files to merge")
    print(f"Output file: {output_path}")
    print("-" * 50)

    total_lines = 0

    with output_path.open("w", encoding="utf-8") as outfile:
        for i, jsonl_file in enumerate(jsonl_files, 1):
            print(f"[{i}/{len(jsonl_files)}] Processing: {jsonl_file.name}")

            try:
                with jsonl_file.open("r", encoding="utf-8") as infile:
                    lines_in_file = 0

                    for line in infile:
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            json.loads(line)
                            outfile.write(line + "\n")
                            lines_in_file += 1
                            total_lines += 1
                        except json.JSONDecodeError:
                            print(f"  Skipping invalid JSON line in {jsonl_file.name}")

                    print(f"  Merged {lines_in_file} lines")

            except Exception as e:
                print(f"  Error processing {jsonl_file.name}: {e}")

    print("-" * 50)
    print(f"Successfully merged {total_lines} total lines")
    print(f"Output saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Merge JSONL files from a directory.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data_creation/dataset"),
        help="Directory containing JSONL files.",
    )
    parser.add_argument(
        "--output",
        default="merged_data.jsonl",
        help="Output filename to create inside --input-dir.",
    )
    args = parser.parse_args()

    print("JSONL File Merger")
    print("=" * 50)
    merge_jsonl_files(args.input_dir, args.output)
    print("\nDone.")


if __name__ == "__main__":
    main()
