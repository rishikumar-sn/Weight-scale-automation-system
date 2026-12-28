"""Station credentials and the shared EMBSYS LOS transport."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

LEGACY_OVERRIDES = ("EMBSYS_LOS_URL", "EMBSYS_LOS_STATION_ID", "EMBSYS_LOS_TOKEN_FILE")
INSPECTION_SAMPLES_ROUTE = "inspection/samples"


def config_directory():
    fallback = Path(os.environ.get("LOCALAPPDATA") or Path.home()) if os.name == "nt" else Path.home() / ".config"
    return Path(os.environ.get("XDG_CONFIG_HOME") or fallback).expanduser() / "embsys-los"


def station_endpoint(url):
    endpoint = urlsplit(url.rstrip("/"))
    if (
        endpoint.scheme not in ("http", "https") or not endpoint.hostname
        or endpoint.path not in ("", "/api/v1") or endpoint.username or endpoint.password
        or endpoint.query or endpoint.fragment or any(char.isspace() for char in url)
    ):
        raise ValueError("Enter the LOS address as http://host:port or https://host:port.")
    port = endpoint.port if endpoint.port is not None else (443 if endpoint.scheme == "https" else 80)
    if port == 0:
        raise ValueError("Enter a valid LOS port.")
    return endpoint, port


class LOSResponseError(Exception):
    def __init__(self, status: int, detail=None):
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class StationConnection:
    url: str
    station_id: str
    branch_code: str = ""
    token: str = field(default="", repr=False)
    token_path: Path | None = None
    fallback_url: str = ""

    @property
    def urls(self):
        return (self.url, self.fallback_url) if self.fallback_url else (self.url,)

    def auth_headers(self):
        token = self.token
        if self.token_path is not None:
            try:
                token = self.token_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ValueError("Save the station token in the configured token file.") from exc
        if not token or any(not 33 <= ord(char) <= 126 for char in token):
            raise ValueError("Enter one valid station token.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.station_id):
            raise ValueError("Enter a valid LOS station ID.")
        return {"X-Station-ID": self.station_id, "Authorization": f"Bearer {token}"}

    def request(self, route, *, body=None, headers=None):
        return self._request("POST", f"/api/v1/station/{route}", self.urls, body, headers, station_route=route)

    @property
    def call_urls(self):
        endpoints = ((url, station_endpoint(url)[0]) for url in self.urls if url)
        return tuple(url for url, endpoint in endpoints if endpoint.scheme == "https"
                     or endpoint.hostname in {"127.0.0.1", "::1", "localhost"})

    def call_request(self, method, suffix="", payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        urls = self.call_urls
        if not urls:
            raise ValueError("Live calling requires an HTTPS LOS address or a loopback test server.")
        return self._request(method, f"/api/v1/calls{suffix}", urls, body,
                             {"Content-Type": "application/json"} if body is not None else None)

    def call_result(self, suffix, metadata, image):
        from uuid import uuid4

        boundary = uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n'
                .encode() + json.dumps(metadata).encode() + b"\r\n")
        if image is not None:
            body += (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="evidence.jpg"\r\n'
                     'Content-Type: image/jpeg\r\n\r\n').encode() + image + b"\r\n"
        body += f"--{boundary}--\r\n".encode()
        urls = self.call_urls
        if not urls:
            raise ValueError("Remote auditing requires an HTTPS LOS address or a loopback test server.")
        return self._request("POST", f"/api/v1/calls{suffix}", urls, body,
                             {"Content-Type": f"multipart/form-data; boundary={boundary}"})

    def _request(self, method, path, urls, body, headers, *, station_route=None):
        auth = self.auth_headers()
        timeout = 12 if path.endswith(("/result", "/video-result")) else 3
        for url in urls:
            endpoint, port = station_endpoint(url)
            connection_type = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
            connection = connection_type(endpoint.hostname, port, timeout=timeout)
            try:
                connection.connect()
            except OSError:
                connection.close()
                if url == urls[-1]:
                    raise
            else:
                break
        # After connecting, send the POST once. A response failure can occur
        # after LOS has already processed the request.
        try:
            connection.request(
                method, path, body=body, headers={**auth, **(headers or {})},
            )
            with connection.getresponse() as response:
                if station_route is None:
                    if response.status == 204:
                        return None
                    if 200 <= response.status < 300:
                        return json.loads(response.read(1024 * 1024))
                    try:
                        detail = json.loads(response.read(16 * 1024)).get("detail")
                    except (ValueError, AttributeError):
                        detail = None
                    raise LOSResponseError(response.status, detail)
                if station_route == INSPECTION_SAMPLES_ROUTE:
                    if response.status != 204:
                        raise LOSResponseError(response.status)
                    return None
                if response.status == 204 and station_route.endswith("/acknowledge-cancellation"):
                    return None
                if response.status != 200:
                    raise LOSResponseError(response.status)
                return json.loads(response.read(128 * 1024))
        finally:
            connection.close()

    def check_in(self):
        result = self.request("check-in")
        self.validate_check_in(result)
        return result

    def validate_check_in(self, result, *, require_identity=True):
        if not isinstance(result, dict) or "job" not in result:
            raise ValueError("LOS returned an invalid check-in response.")
        if (require_identity or "station_id" in result) and result.get("station_id") != self.station_id:
            raise ValueError("LOS returned a different station ID.")
        server_branch = result.get("branch_code")
        if server_branch and self.branch_code and server_branch != self.branch_code:
            raise ValueError("LOS returned a different branch code. Check the station assignment with your LOS administrator.")


def load_station_connection():
    directory = config_directory()
    profile = directory / "station-connection.json"
    if not any(name in os.environ for name in LEGACY_OVERRIDES):
        try:
            contents = profile.read_text(encoding="utf-8")
        except FileNotFoundError:
            pass
        else:
            try:
                values = json.loads(contents)
                fields = {key: values[key] for key in ("url", "station_id", "branch_code", "token")}
                if not all(isinstance(value, str) and value for value in fields.values()):
                    raise ValueError
                fallback_url = values.get("fallback_url", "")
                if not isinstance(fallback_url, str):
                    raise ValueError
                if fallback_url:
                    station_endpoint(fallback_url)
                return StationConnection(**fields, fallback_url=fallback_url)
            except (KeyError, TypeError, ValueError):
                raise ValueError("The LOS pairing file is invalid. Run station setup again.") from None

    legacy_directory = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "embsys-los"
    token_path = Path(os.environ.get("EMBSYS_LOS_TOKEN_FILE", legacy_directory / "station-token")).expanduser()
    url = os.environ.get("EMBSYS_LOS_URL")
    if url is None:
        try:
            url = token_path.with_name("server-url").read_text(encoding="utf-8")
        except FileNotFoundError:
            url = "http://192.168.1.1:8080" if token_path.is_file() else ""
    return StationConnection(
        url=url.strip(),
        station_id=os.environ.get("EMBSYS_LOS_STATION_ID", "EI-A-001" if token_path.is_file() else "").strip(),
        token_path=token_path,
    )
