import csv
import os
from datetime import datetime
from typing import Optional
import pandas as pd


def filter_player_statistics_since_2000(
    input_path: Optional[str] = None,
    output_path: Optional[str] = None,
    year_threshold: int = 2000,
) -> int:
    """
    Read PlayerStatistics.csv, drop rows before the given year, and write PlayerStatistics2000.csv.

    Returns the number of rows written to the output file (excluding header).
    """
    base_dir = os.path.dirname(__file__)
    if input_path is None:
        input_path = os.path.join(base_dir, "data", "PlayerStatistics.csv")
    if output_path is None:
        output_path = os.path.join(base_dir, "data", "PlayerStatistics2000.csv")

    rows_written = 0
    with open(input_path, "r", encoding="utf-8", errors="replace", newline="") as f_in, open(
        output_path, "w", encoding="utf-8", newline=""
    ) as f_out:
        reader = csv.reader(f_in)
        writer = csv.writer(f_out)

        # The 5th column (index 4) is an ISO8601 game datetime like "2025-11-14T21:30:00Z".
        DATE_COL_INDEX = 4

        def parse_year_from_iso8601(cell: Optional[str]) -> Optional[int]:
            if cell is None:
                return None
            text = str(cell).strip()
            if not text:
                return None
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                return dt.year
            except ValueError:
                return None

        first_row = next(reader, None)
        if first_row is None:
            return 0
        if len(first_row) <= DATE_COL_INDEX:
            writer.writerow(first_row)
            header_present = True
        else:
            first_row_year = parse_year_from_iso8601(first_row[DATE_COL_INDEX])
            header_present = first_row_year is None

        if header_present:
            writer.writerow(first_row)
        else:
            if first_row_year is not None and first_row_year >= year_threshold:
                writer.writerow(first_row)
                rows_written += 1

        for row in reader:
            if len(row) <= DATE_COL_INDEX:
                continue
            year_value = parse_year_from_iso8601(row[DATE_COL_INDEX])
            if year_value is None:
                continue
            if year_value >= year_threshold:
                writer.writerow(row)
                rows_written += 1

    return rows_written


def _parse_bool(cell: Optional[str]) -> bool:
    """
    Normalize various truthy strings to boolean True.
    Treat anything else (including empty) as False.
    """
    if cell is None:
        return False
    text = str(cell).strip().lower()
    return text in {"true", "t", "1", "yes", "y"}


def split_player_statistics_by_position(
    players_path: Optional[str] = None,
    stats_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """
    Create three CSVs from PlayerStatistics2000.csv using Players.csv position flags:
    - PlayerStatistics2000_Guards.csv
    - PlayerStatistics2000_Forwards.csv
    - PlayerStatistics2000_Centers.csv
    A player can appear in multiple files if they have multiple position flags.
    Returns counts per output file.
    """
    base_dir = os.path.dirname(__file__)
    if players_path is None:
        players_path = os.path.join(base_dir, "data", "Players.csv")
    if stats_path is None:
        stats_path = os.path.join(base_dir, "data", "PlayerStatistics2000.csv")
    if output_dir is None:
        output_dir = os.path.join(base_dir, "data")

    # Build position index from Players.csv
    guard_ids = set()
    forward_ids = set()
    center_ids = set()
    with open(players_path, "r", encoding="utf-8", errors="replace", newline="") as f_players:
        p_reader = csv.DictReader(f_players)
        for prow in p_reader:
            person_id = (prow.get("personId") or "").strip()
            if not person_id:
                continue
            if _parse_bool(prow.get("guard")):
                guard_ids.add(person_id)
            if _parse_bool(prow.get("forward")):
                forward_ids.add(person_id)
            if _parse_bool(prow.get("center")):
                center_ids.add(person_id)

    # Prepare outputs
    guards_path = os.path.join(output_dir, "PlayerStatistics2000_Guards.csv")
    forwards_path = os.path.join(output_dir, "PlayerStatistics2000_Forwards.csv")
    centers_path = os.path.join(output_dir, "PlayerStatistics2000_Centers.csv")

    counts = {"guards": 0, "forwards": 0, "centers": 0}
    with open(stats_path, "r", encoding="utf-8", errors="replace", newline="") as f_stats, \
         open(guards_path, "w", encoding="utf-8", newline="") as f_g, \
         open(forwards_path, "w", encoding="utf-8", newline="") as f_f, \
         open(centers_path, "w", encoding="utf-8", newline="") as f_c:
        reader = csv.reader(f_stats)
        writer_g = csv.writer(f_g)
        writer_f = csv.writer(f_f)
        writer_c = csv.writer(f_c)

        header = next(reader, None)
        if header is None:
            return counts
        # Find personId column by name (skip if missing)
        try:
            person_idx = header.index("personId")
        except ValueError:
            return counts

        # Write headers to each file
        writer_g.writerow(header)
        writer_f.writerow(header)
        writer_c.writerow(header)

        for row in reader:
            if len(row) <= person_idx:
                continue
            pid = (row[person_idx] or "").strip()
            wrote_any = False
            if pid in guard_ids:
                writer_g.writerow(row)
                counts["guards"] += 1
                wrote_any = True
            if pid in forward_ids:
                writer_f.writerow(row)
                counts["forwards"] += 1
                wrote_any = True
            if pid in center_ids:
                writer_c.writerow(row)
                counts["centers"] += 1
                wrote_any = True
            # Rows with unknown personId in Players.csv are skipped

    return counts


def create_position_season_files(
    players_path: Optional[str] = None,
    stats_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    year_threshold: int = 1999,
) -> int:
    """
    Create position-season specific CSV files from PlayerStatistics2000.csv.

    For each position (guards/forwards/centers) and each season in the data,
    creates a separate file like: PlayerStats_Centers_2024.csv

    This eliminates the need for runtime filtering by playoffs and season.

    Returns the total number of files created.
    """
    base_dir = os.path.dirname(__file__)
    if players_path is None:
        players_path = os.path.join(base_dir, "data", "Players.csv")
    if stats_path is None:
        stats_path = os.path.join(base_dir, "data", "PlayerStatistics2000.csv")
    if output_dir is None:
        output_dir = os.path.join(base_dir, "data")

    # Import here to avoid circular dependency
    from utils import filter_out_playoffs

    # Load player position metadata
    players_df = pd.read_csv(players_path)

    # Build position sets
    def _parse_bool(val):
        if pd.isna(val):
            return False
        return str(val).strip().lower() in {"true", "t", "1", "yes", "y"}

    guard_ids = set(
        players_df[players_df["guard"].apply(_parse_bool)]["personId"].astype(str).str.strip()
    )
    forward_ids = set(
        players_df[players_df["forward"].apply(_parse_bool)]["personId"].astype(str).str.strip()
    )
    center_ids = set(
        players_df[players_df["center"].apply(_parse_bool)]["personId"].astype(str).str.strip()
    )

    # Load statistics
    stats_df = pd.read_csv(stats_path)

    # Filter out playoffs
    stats_df = filter_out_playoffs(stats_df)

    # Extract season from gameDateTimeEst
    gd = stats_df["gameDateTimeEst"].astype(str).str.strip()
    years = pd.to_numeric(gd.str.slice(0, 4), errors="coerce")
    months = pd.to_numeric(gd.str.slice(5, 7), errors="coerce")
    stats_df["season"] = years.where(months >= 10, years - 1).astype("Int64")

    # Filter by year threshold
    stats_df = stats_df[stats_df["season"] >= year_threshold]

    # Ensure personId is string for matching
    stats_df["personId"] = stats_df["personId"].astype(str).str.strip()

    # Get unique seasons
    seasons = sorted(stats_df["season"].dropna().unique())

    position_map = {
        "Guards": guard_ids,
        "Forwards": forward_ids,
        "Centers": center_ids,
    }

    files_created = 0

    # Create file for each position-season combination
    for position_name, position_ids in position_map.items():
        # Filter to this position
        position_df = stats_df[stats_df["personId"].isin(position_ids)]

        for season in seasons:
            # Filter to this season
            season_df = position_df[position_df["season"] == season]

            if len(season_df) > 0:
                # Drop the temporary season column before saving
                output_df = season_df.drop(columns=["season"])

                # Write to file
                output_path = os.path.join(
                    output_dir, f"PlayerStats_{position_name}_{int(season)}.csv"
                )
                output_df.to_csv(output_path, index=False)
                files_created += 1
                print(f"Created: PlayerStats_{position_name}_{int(season)}.csv ({len(output_df)} rows)")

    return files_created


if __name__ == "__main__":
    written = filter_player_statistics_since_2000(year_threshold=1999)
    print(f"Wrote {written} rows to data/PlayerStatistics2000.csv")
    counts = split_player_statistics_by_position()
    print(
        "Split PlayerStatistics2000.csv by position -> "
        f"guards: {counts['guards']}, forwards: {counts['forwards']}, centers: {counts['centers']}"
    )
    print("\nCreating position-season specific files...")
    file_count = create_position_season_files(year_threshold=1999)
    print(f"\nTotal files created: {file_count}")
