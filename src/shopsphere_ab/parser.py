"""Read Nginx click logs and group them into clean click and visitor tables."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTROL_LOG = PROJECT_ROOT / "data" / "control_add_to_cart_access.log"
DEFAULT_TREATMENT_LOG = PROJECT_ROOT / "data" / "treatment_add_to_cart_buy_now_access.log"

NGINX_LOG_PATTERN = re.compile(
    r"^(?P<ip>\S+) - - \[(?P<time>[^\]]+)\] "
    r'"(?P<method>\S+) (?P<path>\S+) (?P<protocol>[^"]+)" '
    r"(?P<status>\d+) (?P<bytes>\d+) "
    r'"(?P<referrer>[^"]*)" "(?P<user_agent>[^"]*)" '
    r"rt=(?P<request_time>\S+) request_id=(?P<request_id>\S+) "
    r"visitor_id=(?P<visitor_id>\S+) experiment=(?P<experiment>\S+) "
    r"variant=(?P<variant>\S+) device=(?P<device>\S+) "
    r"browser=(?P<browser>[a-z_]+)"
    r"(?: cta=(?P<cta>[a-z_]+))?$"
)


@dataclass(frozen=True)
class ExperimentDatasets:
    """Clean tables built from the raw control and treatment Nginx logs."""

    control_clicks: pd.DataFrame
    treatment_clicks: pd.DataFrame
    combined_clicks: pd.DataFrame
    treatment_visitors: pd.DataFrame
    unparsed_line_counts: dict[str, int]


def extract_operating_system(user_agent: str) -> str:
    """Pull OS name from the browser User-Agent string (check phones before Linux)."""
    for keyword, label in [
        ("iPhone", "iOS"),
        ("iPad", "iOS"),
        ("Android", "Android"),
        ("Windows", "Windows"),
        ("Macintosh", "macOS"),
        ("Linux", "Linux"),
    ]:
        if keyword in user_agent:
            return label
    return "Other"


def read_nginx_log(log_path: Path) -> tuple[pd.DataFrame, int]:
    """Parse one Nginx access log into a typed pandas DataFrame."""
    # Step 1: Match every line against the Nginx pattern.
    records: list[dict[str, str | None]] = []
    unparsed_count = 0
    with log_path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            match = NGINX_LOG_PATTERN.match(line)
            if match is None:
                unparsed_count += 1
                continue
            records.append(match.groupdict())

    if not records:
        raise ValueError(f"No valid Nginx log records found in {log_path}")

    # Step 2: Convert text fields into numbers, UTC timestamps, and India local hours.
    clicks = pd.DataFrame(records)
    clicks["status"] = clicks["status"].astype(int)
    clicks["bytes"] = clicks["bytes"].astype(int)
    clicks["request_time"] = clicks["request_time"].astype(float)
    clicks["timestamp"] = pd.to_datetime(clicks["time"], format="%d/%b/%Y:%H:%M:%S %z", utc=True)
    clicks["cta"] = clicks["cta"].fillna("add_to_cart")

    ist = clicks["timestamp"].dt.tz_convert("Asia/Kolkata")
    clicks["ist_date"] = ist.dt.date
    clicks["ist_hour"] = ist.dt.hour
    clicks["ist_dayofweek"] = ist.dt.dayofweek
    clicks["operating_system"] = clicks["user_agent"].map(extract_operating_system)
    clicks["is_ipv6"] = clicks["ip"].str.contains(":", regex=False)
    clicks["is_http_success"] = clicks["status"].between(200, 299)
    clicks["is_buy_now"] = clicks["cta"] == "buy_now"
    clicks["is_mobile_safari"] = (clicks["device"] == "mobile") & (clicks["browser"] == "safari")
    return clicks, unparsed_count


def load_experiment_datasets(
    control_log_path: Path = DEFAULT_CONTROL_LOG,
    treatment_log_path: Path = DEFAULT_TREATMENT_LOG,
) -> ExperimentDatasets:
    """Load both logs and keep each visitor's first chronological click."""
    # Step 1: Read control and treatment logs and combine them.
    control_clicks, control_unparsed = read_nginx_log(Path(control_log_path))
    treatment_clicks, treatment_unparsed = read_nginx_log(Path(treatment_log_path))
    combined_clicks = pd.concat([control_clicks, treatment_clicks], ignore_index=True)

    # Step 2: Sort oldest-to-newest so keep="first" picks each person's true first click.
    first_clicks = (
        combined_clicks.sort_values("timestamp", kind="mergesort")
        .drop_duplicates(subset=["variant", "visitor_id"], keep="first")
        .reset_index(drop=True)
    )

    # Step 3: Slice treatment visitors and tag Mobile Safari vs everyone else.
    treatment_visitors = first_clicks[first_clicks["variant"] == "treatment"].copy()
    treatment_visitors["visitor_group"] = "Other visitors"
    treatment_visitors.loc[treatment_visitors["is_mobile_safari"], "visitor_group"] = "Mobile Safari"

    return ExperimentDatasets(
        control_clicks=control_clicks,
        treatment_clicks=treatment_clicks,
        combined_clicks=combined_clicks,
        treatment_visitors=treatment_visitors,
        unparsed_line_counts={"control": control_unparsed, "treatment": treatment_unparsed},
    )
