"""
Extract CGM data from JSONL file and save to CSV.

Reads JSONL file where each line contains a record with "cgm_data" field,
extracts all CGM points (timestamp, value), and saves to CSV with columns:
- ID: subject_id from the JSONL record
- date: Timestamp string in format "YYYY-MM-DD HH:MM:SS" (space separator)
- CGM: glucose value (float)
"""

import argparse
import json
from datetime import datetime
from typing import Any, List, Tuple

ISO_TS = "%Y-%m-%dT%H:%M:%S"


def _parse_iso(ts: str) -> datetime:
    """Parse ISO timestamp string to datetime (supports both T and space separator)."""
    # Try with T first, then with space
    try:
        return datetime.strptime(ts, ISO_TS)
    except ValueError:
        return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def _safe_float(x: Any) -> float:
    """Safely convert value to float, returning NaN for invalid values."""
    if x is None:
        return float("nan")
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if s.lower() in {"nan", "none", ""}:
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")
    return float("nan")


def extract_cgm_points(input_jsonl: str) -> List[Tuple[datetime, float, Any]]:
    """Extract all CGM points from JSONL file with subject_id."""
    pts: List[Tuple[datetime, float, Any]] = []
    
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                subject_id = record.get("subject_id", "")
                cgm_data = record.get("cgm_data", []) or []
                
                for item in cgm_data:
                    if not (isinstance(item, list) or isinstance(item, tuple)) or len(item) < 2:
                        continue
                    ts, val = item[0], item[1]
                    if not isinstance(ts, str):
                        continue
                    try:
                        dt = _parse_iso(ts)
                        pts.append((dt, _safe_float(val), subject_id))
                    except ValueError:
                        continue
            except Exception:
                continue
    
    # Sort by timestamp
    pts.sort(key=lambda x: x[0])
    return pts


def save_to_csv(pts: List[Tuple[datetime, float, Any]], output_csv: str) -> None:
    """Save CGM points to CSV file."""
    import csv
    
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "date", "CGM"])
        for dt, val, subject_id in pts:
            # Format as "YYYY-MM-DD HH:MM:SS" (space instead of T)
            date_str = dt.strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([subject_id, date_str, val])


def main():
    parser = argparse.ArgumentParser(description="Extract CGM data from JSONL to CSV")
    parser.add_argument("--input-jsonl", required=True, help="Input JSONL file path")
    parser.add_argument("--output-csv", required=True, help="Output CSV file path")
    args = parser.parse_args()
    
    print(f"Extracting CGM data from {args.input_jsonl}...")
    pts = extract_cgm_points(args.input_jsonl)
    print(f"Found {len(pts)} CGM points, Saving ...")    
    save_to_csv(pts, args.output_csv)


if __name__ == "__main__":
    main()

