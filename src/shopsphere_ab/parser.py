"""Layer 0: Nginx access log parser, user-agent enrichment, and visitor deduplication."""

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
    """Container holding click-level and visitor-level experiment tables."""

    control_clicks: pd.DataFrame
    treatment_clicks: pd.DataFrame
    combined_clicks: pd.DataFrame
    visitor_first_clicks: pd.DataFrame
    treatment_visitors: pd.DataFrame
    unparsed_line_counts: dict[str, int]


def extract_operating_system(user_agent: str) -> str:
    """Infer broad operating system family from the raw HTTP User-Agent string."""
    if "iPhone" in user_agent or "iPad" in user_agent:
        return "iOS"
    if "Android" in user_agent:
        return "Android"
    if "Windows" in user_agent:
        return "Windows"
    if "Macintosh" in user_agent:
        return "macOS"
    if "Linux" in user_agent:
        return "Linux"
    return "Other"


def extract_device_model(user_agent: str) -> str:
    """Extract coarse hardware token (iPhone OS version or Android model) for forensic grouping."""
    iphone_match = re.search(r"iPhone OS (\d+_\d+)", user_agent)
    if iphone_match:
        return f"iPhone_iOS_{iphone_match.group(1)}"

    android_match = re.search(r"Android \d+;\s*(?:en-US;\s*)?([^;)]+)\)", user_agent)
    if android_match:
        return f"Android_{android_match.group(1).strip()}"

    if "Windows NT" in user_agent:
        return "Windows_Desktop"
    if "Macintosh" in user_agent:
        return "Mac_Desktop"
    if "X11; Linux" in user_agent:
        return "Linux_Desktop"
    return "Other_Device"


def read_nginx_log(log_path: Path) -> tuple[pd.DataFrame, int]:
    """Parse a single ShopSphere Nginx access log into a typed pandas DataFrame."""
    # Step 1: Parse each log line with strict full-line regex and track any unparsed rows.
    parsed_records: list[dict[str, str | None]] = []
    unparsed_count = 0

    with log_path.open(encoding="utf-8") as log_handle:
        for raw_line in log_handle:
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue
            regex_match = NGINX_LOG_PATTERN.match(stripped_line)
            if regex_match is None:
                unparsed_count += 1
                continue
            parsed_records.append(regex_match.groupdict())

    if not parsed_records:
        raise ValueError(f"No valid Nginx log records found in {log_path}")

    # Step 2: Enforce numeric, datetime, and categorical column types.
    click_frame = pd.DataFrame(parsed_records)
    click_frame["status"] = click_frame["status"].astype(int)
    click_frame["bytes"] = click_frame["bytes"].astype(int)
    click_frame["request_time"] = click_frame["request_time"].astype(float)
    click_frame["timestamp"] = pd.to_datetime(
        click_frame["time"],
        format="%d/%b/%Y:%H:%M:%S %z",
        utc=True,
    )
    # Control page exposes only Add to Cart, so missing cta tags map deterministically to add_to_cart.
    click_frame["cta"] = click_frame["cta"].fillna("add_to_cart")

    # Step 3: Derive forensic enrichment columns available prior to server response.
    ist_timestamps = click_frame["timestamp"].dt.tz_convert("Asia/Kolkata")
    click_frame["ist_date"] = ist_timestamps.dt.date
    click_frame["ist_hour"] = ist_timestamps.dt.hour
    click_frame["ist_dayofweek"] = ist_timestamps.dt.dayofweek
    click_frame["operating_system"] = click_frame["user_agent"].map(extract_operating_system)
    click_frame["device_model"] = click_frame["user_agent"].map(extract_device_model)
    click_frame["is_ipv6"] = click_frame["ip"].str.contains(":", regex=False)
    click_frame["is_http_success"] = click_frame["status"].between(200, 299)
    click_frame["is_buy_now"] = click_frame["cta"] == "buy_now"
    click_frame["is_mobile_safari"] = (
        (click_frame["device"] == "mobile") & (click_frame["browser"] == "safari")
    )

    return click_frame, unparsed_count


def load_experiment_datasets(
    control_log_path: Path = DEFAULT_CONTROL_LOG,
    treatment_log_path: Path = DEFAULT_TREATMENT_LOG,
) -> ExperimentDatasets:
    """Load both Nginx logs and construct click-level and first-click visitor-level tables."""
    # Step 1: Load both experiment arm logs independently.
    control_clicks, control_unparsed = read_nginx_log(Path(control_log_path))
    treatment_clicks, treatment_unparsed = read_nginx_log(Path(treatment_log_path))
    combined_clicks = pd.concat([control_clicks, treatment_clicks], ignore_index=True)

    # Step 2: Deduplicate to each visitor's chronological first CTA click within each variant.
    visitor_first_clicks = (
        combined_clicks.sort_values("timestamp", kind="mergesort")
        .drop_duplicates(subset=["variant", "visitor_id"], keep="first")
        .reset_index(drop=True)
    )

    # Step 3: Slice treatment visitors and attach the binary visitor group label from the guide.
    treatment_visitors = visitor_first_clicks[
        visitor_first_clicks["variant"] == "treatment"
    ].copy()
    treatment_visitors["visitor_group"] = "Other visitors"
    treatment_visitors.loc[
        treatment_visitors["is_mobile_safari"],
        "visitor_group",
    ] = "Mobile Safari"

    return ExperimentDatasets(
        control_clicks=control_clicks,
        treatment_clicks=treatment_clicks,
        combined_clicks=combined_clicks,
        visitor_first_clicks=visitor_first_clicks,
        treatment_visitors=treatment_visitors,
        unparsed_line_counts={
            "control": control_unparsed,
            "treatment": treatment_unparsed,
        },
    )
