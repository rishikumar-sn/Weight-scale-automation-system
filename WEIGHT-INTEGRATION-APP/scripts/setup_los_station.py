"""Pair a device using the station identity and token issued by its LOS administrator."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from getpass import GetPassWarning, getpass
from http.client import HTTPException
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.services.los_station import (
    LEGACY_OVERRIDES, LOSResponseError, StationConnection, config_directory, load_station_connection,
)


def save_connection(connection):
    directory = config_directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "station-connection.json"
    fd, temporary = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump({
                "url": connection.url,
                "station_id": connection.station_id,
                "branch_code": connection.branch_code,
                "token": connection.token,
            }, output)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check in with the saved configuration.")
    args = parser.parse_args()
    if args.check:
        connection = load_station_connection()
        if not connection.url:
            raise ValueError("This station has no LOS configuration. Run setup first.")
    else:
        overrides = [name for name in LEGACY_OVERRIDES if name in os.environ]
        if overrides:
            raise ValueError(f"Clear these environment overrides before pairing: {', '.join(overrides)}")
        print("Use the station ID, branch code and token issued for this device by the LOS administrator.")
        url = input("LOS server URL: ").strip()
        station_id = input("Machine / station ID: ").strip()
        branch = input("Assigned branch code: ").strip()
        if not branch or len(branch) > 80 or not branch.isprintable():
            raise ValueError("Enter the branch code assigned by the LOS administrator.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            token = getpass("Station token (hidden): ").strip()
        connection = StationConnection(url, station_id, branch, token)

    result = connection.check_in()
    print(f"LOS accepted station {connection.station_id}.")
    if result.get("branch_code"):
        print(f"LOS branch assignment: {result['branch_code']}.")
    elif connection.branch_code:
        print(f"Recorded branch code: {connection.branch_code}. Confirm the assignment in LOS.")
    if not args.check:
        path = save_connection(connection)
        print(f"Pairing saved in {path}. Start or restart the app to use it.")


if __name__ == "__main__":
    try:
        main()
    except LOSResponseError as error:
        if error.status in (401, 403):
            sys.exit("LOS rejected this station ID or token. Ask the LOS administrator to verify its registration.")
        sys.exit(f"LOS check-in failed (HTTP {error.status}).")
    except (EOFError, KeyboardInterrupt, GetPassWarning):
        sys.exit("Pairing requires an interactive terminal with hidden token entry.")
    except json.JSONDecodeError:
        sys.exit("LOS returned an invalid check-in response.")
    except (ValueError, OSError, HTTPException) as error:
        sys.exit(f"Station setup failed. {error}")
