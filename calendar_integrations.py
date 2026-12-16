import ctypes
import json
import os
import re
import tempfile
import threading
import uuid
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import requests

from planner import DEFAULT_DB_PATH, _connect, initialize_database, save_calendar_events


CANVAS_ORIGIN = "https://thomasmore.instructure.com"
GRAPH_SCOPES = ["Calendars.ReadBasic"]
GRAPH_AUTHORITY = "https://login.microsoftonline.com/organizations"
REQUEST_TIMEOUT = 20
ICS_MAX_BYTES = 10 * 1024 * 1024
_flow_lock = threading.Lock()
_sync_lock = threading.Lock()
_credentials_lock = threading.RLock()
_outlook_flows = {}


class CalendarIntegrationError(RuntimeError):
    pass


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _credential_path(db_path=DEFAULT_DB_PATH):
    return Path(db_path).parent / "credentials.dpapi"


def _dpapi_transform(data, protect):
    if os.name != "nt":
        raise CalendarIntegrationError(
            "Secure calendar credential storage is currently supported on Windows."
        )

    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
        ]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function_name = "CryptProtectData" if protect else "CryptUnprotectData"
    transform = getattr(crypt32, function_name)
    transform.argtypes = [
        ctypes.POINTER(DataBlob),
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(DataBlob),
    ]
    transform.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    input_buffer = ctypes.create_string_buffer(data)
    input_blob = DataBlob(
        len(data),
        ctypes.cast(input_buffer, ctypes.POINTER(ctypes.c_ubyte)),
    )
    output_blob = DataBlob()
    description = "Daybook local calendar credentials" if protect else None
    if not transform(
        ctypes.byref(input_blob),
        description,
        None,
        None,
        None,
        0x1,
        ctypes.byref(output_blob),
    ):
        raise OSError(ctypes.get_last_error(), "Windows credential protection failed.")

    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        kernel32.LocalFree(output_blob.pbData)


def _load_credentials(db_path=DEFAULT_DB_PATH):
    path = _credential_path(db_path)
    if not path.exists():
        return {}
    try:
        protected = path.read_bytes()
        decoded = _dpapi_transform(protected, protect=False)
        credentials = json.loads(decoded.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CalendarIntegrationError(
            "Could not read the encrypted calendar credentials on this device."
        ) from error
    if not isinstance(credentials, dict):
        raise CalendarIntegrationError("The saved calendar credentials are invalid.")
    return credentials


def _save_credentials(credentials, db_path=DEFAULT_DB_PATH):
    path = _credential_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        protected = _dpapi_transform(
            json.dumps(credentials, separators=(",", ":")).encode("utf-8"),
            protect=True,
        )
    except OSError as error:
        raise CalendarIntegrationError(
            "Windows could not securely encrypt the calendar credentials."
        ) from error
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix="credentials-",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(protected)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def connection_status(db_path=DEFAULT_DB_PATH):
    credentials = _load_credentials(db_path)
    outlook_cache = credentials.get("outlook_cache", "")
    return {
        "canvas": {
            "connected": bool(credentials.get("canvas_token")),
            "name": "Canvas · Thomas More",
        },
        "outlook": {
            "connected": bool(outlook_cache),
            "configured": bool(credentials.get("outlook_client_id")),
            "name": "Outlook · Microsoft 365",
        },
        "ics": {
            "connected": bool(credentials.get("ics_url")),
            "name": "Calendar feed (.ics)",
        },
    }


def _utc_datetime(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise CalendarIntegrationError("A calendar returned an invalid event date.") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _date_range():
    now = datetime.now().astimezone()
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=30)
    return (
        start.astimezone(timezone.utc).isoformat(),
        end.astimezone(timezone.utc).isoformat(),
    )


def _api_get(url, token, provider, extra_headers=None):
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    request = Request(url, headers=headers)
    try:
        opener = build_opener(_NoRedirectHandler())
        with opener.open(request, timeout=REQUEST_TIMEOUT) as response:
            return (
                json.loads(response.read().decode("utf-8")),
                response.headers.get("Link", ""),
            )
    except HTTPError as error:
        if provider == "canvas" and error.code in (401, 403):
            raise CalendarIntegrationError(
                "Canvas rejected the access token. Check it and its calendar permissions."
            ) from error
        if provider == "outlook" and error.code in (401, 403):
            raise CalendarIntegrationError(
                "Microsoft needs you to reconnect Outlook and approve read-only calendar access."
            ) from error
        raise CalendarIntegrationError(
            f"{provider.title()} calendar request failed (HTTP {error.code})."
        ) from error
    except (URLError, TimeoutError) as error:
        raise CalendarIntegrationError(
            f"Could not reach the {provider.title()} calendar service."
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CalendarIntegrationError(
            f"{provider.title()} returned an invalid calendar response."
        ) from error


def _fetch_canvas_events(token, start_at=None, end_at=None):
    if start_at is None or end_at is None:
        start_at, end_at = _date_range()

    profile, _ = _api_get(
        CANVAS_ORIGIN + "/api/v1/users/self/profile", token, "canvas"
    )
    if not isinstance(profile, dict) or not profile.get("id"):
        raise CalendarIntegrationError("Canvas did not return the signed-in user profile.")
    courses = _fetch_canvas_pages(
        CANVAS_ORIGIN
        + "/api/v1/courses?"
        + urlencode({"enrollment_state": "active", "per_page": 100}),
        token,
    )
    contexts = ["user_" + str(profile["id"])]
    contexts.extend(
        "course_" + str(course["id"])
        for course in courses
        if isinstance(course, dict) and course.get("id")
    )
    events_by_id = {}
    for event_type in ("event", "assignment"):
        for offset in range(0, len(contexts), 10):
            context_batch = contexts[offset : offset + 10]
            query = urlencode(
                [
                    ("start_date", start_at),
                    ("end_date", end_at),
                    ("per_page", "100"),
                    ("type", event_type),
                    *[("context_codes[]", context) for context in context_batch],
                ]
            )
            url = CANVAS_ORIGIN + "/api/v1/calendar_events?" + query
            for item in _fetch_canvas_pages(url, token):
                start = item.get("start_at")
                if not item.get("id") or not item.get("title") or not start:
                    continue
                events_by_id[str(item["id"])] = {
                    "id": item["id"],
                    "title": item["title"],
                    "start_at": _utc_datetime(start).isoformat(),
                    "end_at": (
                        _utc_datetime(item["end_at"]).isoformat()
                        if item.get("end_at")
                        else None
                    ),
                    "location": item.get("location_name") or "",
                    "web_url": item.get("html_url") or "",
                }
    return list(events_by_id.values())


def _fetch_canvas_pages(url, token):
    results = []
    next_url = url
    seen_urls = set()
    while next_url:
        if next_url in seen_urls or len(seen_urls) >= 100:
            raise CalendarIntegrationError("Canvas returned invalid pagination.")
        seen_urls.add(next_url)
        parsed = urlparse(next_url)
        if parsed.scheme != "https" or parsed.netloc != urlparse(CANVAS_ORIGIN).netloc:
            raise CalendarIntegrationError("Canvas returned an unsafe pagination URL.")
        page, link_header = _api_get(next_url, token, "canvas")
        if not isinstance(page, list):
            raise CalendarIntegrationError("Canvas returned an invalid calendar event list.")
        results.extend(page)
        match = re.search(r'<([^>]+)>;\s*rel="?next"?', link_header)
        next_url = match.group(1) if match else None
    return results


def _fetch_outlook_events(access_token, start_at=None, end_at=None):
    if start_at is None or end_at is None:
        start_at, end_at = _date_range()
    parameters = urlencode(
        {
            "startDateTime": start_at,
            "endDateTime": end_at,
            "$select": "id,subject,start,end,location,webLink",
            "$top": "100",
        }
    )
    next_url = "https://graph.microsoft.com/v1.0/me/calendarView?" + parameters
    events = []
    seen_urls = set()
    while next_url:
        if next_url in seen_urls or len(seen_urls) >= 100:
            raise CalendarIntegrationError("Microsoft returned invalid calendar pagination.")
        seen_urls.add(next_url)
        parsed = urlparse(next_url)
        if parsed.scheme != "https" or parsed.netloc != "graph.microsoft.com":
            raise CalendarIntegrationError("Microsoft returned an unsafe pagination URL.")
        page, _ = _api_get(
            next_url,
            access_token,
            "outlook",
            {"Prefer": 'outlook.timezone="UTC"'},
        )
        if not isinstance(page, dict) or not isinstance(page.get("value"), list):
            raise CalendarIntegrationError("Microsoft returned an invalid calendar response.")
        for item in page["value"]:
            start = item.get("start", {}).get("dateTime")
            if not item.get("id") or not start:
                continue
            end = item.get("end", {}).get("dateTime")
            events.append(
                {
                    "id": item["id"],
                    "title": item.get("subject") or "(No title)",
                    "start_at": _utc_datetime(start).isoformat(),
                    "end_at": _utc_datetime(end).isoformat() if end else None,
                    "location": item.get("location", {}).get("displayName") or "",
                    "web_url": item.get("webLink") or "",
                }
            )
        next_url = page.get("@odata.nextLink")
    return events


def _normalize_ics_url(url):
    """Accept an https:// or webcal:// calendar feed link and return it as https://."""
    if not isinstance(url, str):
        raise ValueError("Paste your calendar's feed link.")
    url = url.strip()
    if url.lower().startswith("webcal://"):
        url = "https://" + url[len("webcal://"):]
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or len(url) > 2048:
        raise ValueError("Paste a calendar feed link that starts with https:// or webcal://.")
    return url


def _download_ics(url):
    """Download a calendar feed, refusing non-https redirects and oversized files."""
    try:
        with requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            headers={"Accept": "text/calendar, */*;q=0.5"},
        ) as response:
            if urlparse(response.url).scheme != "https":
                raise CalendarIntegrationError("The calendar feed redirected to an insecure address.")
            if response.status_code in (401, 403, 404, 410):
                raise CalendarIntegrationError(
                    "The calendar feed link was refused or no longer exists. Copy a fresh link."
                )
            response.raise_for_status()
            chunks = []
            size = 0
            for chunk in response.iter_content(65536):
                size += len(chunk)
                if size > ICS_MAX_BYTES:
                    raise CalendarIntegrationError("The calendar feed is too large (over 10 MB).")
                chunks.append(chunk)
    except requests.exceptions.HTTPError as error:
        raise CalendarIntegrationError(
            f"The calendar feed request failed (HTTP {error.response.status_code})."
        ) from error
    except requests.exceptions.RequestException as error:
        raise CalendarIntegrationError("Could not reach the calendar feed.") from error
    return b"".join(chunks)


def _ics_time(value):
    """Convert an iCalendar date or datetime to UTC. Floating times and all-day
    dates are read as local time on this computer."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.astimezone()
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime.combine(value, time.min).astimezone().astimezone(timezone.utc)
    raise CalendarIntegrationError("The calendar feed contains an invalid event date.")


def _parse_ics_events(data, start_at, end_at):
    """Return the events (with repeats expanded) that occur between start_at and end_at."""
    import icalendar
    import recurring_ical_events

    if b"BEGIN:VCALENDAR" not in data[:4096].upper():
        raise CalendarIntegrationError(
            "That link did not return a calendar file. Check that you copied the iCal/.ics link."
        )
    try:
        calendar = icalendar.Calendar.from_ical(data)
        occurrences = recurring_ical_events.of(calendar).between(
            _utc_datetime(start_at), _utc_datetime(end_at)
        )
    except CalendarIntegrationError:
        raise
    except Exception as error:  # the parser raises many error types for malformed feeds
        raise CalendarIntegrationError("Could not read the events in this calendar feed.") from error

    events = {}
    for item in occurrences:
        if item.name != "VEVENT" or item.get("DTSTART") is None:
            continue
        if str(item.get("STATUS", "")).upper() == "CANCELLED":
            continue
        start = _ics_time(item["DTSTART"].dt)
        end = _ics_time(item["DTEND"].dt) if item.get("DTEND") is not None else None
        title = str(item.get("SUMMARY") or "(No title)")
        uid = str(item.get("UID") or title)
        url = str(item.get("URL") or "")
        events[f"{uid}|{start.isoformat()}"] = {
            "id": f"{uid}|{start.isoformat()}",
            "title": title,
            "start_at": start.isoformat(),
            "end_at": end.isoformat() if end else None,
            "location": str(item.get("LOCATION") or ""),
            "web_url": url if url.startswith("https://") else "",
        }
    return list(events.values())


def _fetch_ics_events(url, start_at=None, end_at=None):
    if start_at is None or end_at is None:
        start_at, end_at = _date_range()
    return _parse_ics_events(_download_ics(url), start_at, end_at)


def configure_ics(url, db_path=DEFAULT_DB_PATH):
    url = _normalize_ics_url(url)
    _fetch_ics_events(url)
    with _credentials_lock:
        credentials = _load_credentials(db_path)
        credentials["ics_url"] = url
        _save_credentials(credentials, db_path)
    return connection_status(db_path)["ics"]


def configure_canvas(token, db_path=DEFAULT_DB_PATH):
    if not isinstance(token, str) or not token.strip() or len(token) > 4096:
        raise ValueError("Enter a valid Canvas access token.")
    token = token.strip()
    _fetch_canvas_events(token)
    with _credentials_lock:
        credentials = _load_credentials(db_path)
        credentials["canvas_token"] = token
        _save_credentials(credentials, db_path)
    return connection_status(db_path)["canvas"]


def configure_outlook(client_id, db_path=DEFAULT_DB_PATH):
    if not isinstance(client_id, str) or not re.fullmatch(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        client_id.strip(),
    ):
        raise ValueError("Enter the Microsoft app's 36-character client ID.")
    with _credentials_lock:
        credentials = _load_credentials(db_path)
        credentials["outlook_client_id"] = client_id.strip()
        credentials.pop("outlook_cache", None)
        _save_credentials(credentials, db_path)
    return connection_status(db_path)["outlook"]


def _new_msal_app(credentials, db_path):
    try:
        import msal
    except ImportError as error:
        raise CalendarIntegrationError(
            "Microsoft sign-in support is not installed. Install the project requirements."
        ) from error
    client_id = credentials.get("outlook_client_id")
    if not client_id:
        raise CalendarIntegrationError(
            "Configure your Microsoft app client ID before connecting Outlook."
        )
    cache = msal.SerializableTokenCache()
    serialized = credentials.get("outlook_cache")
    if serialized:
        cache.deserialize(serialized)
    app = msal.PublicClientApplication(
        client_id,
        authority=GRAPH_AUTHORITY,
        token_cache=cache,
    )
    return app, cache


def start_outlook_login(db_path=DEFAULT_DB_PATH):
    credentials = _load_credentials(db_path)
    app, cache = _new_msal_app(credentials, db_path)
    try:
        flow = app.initiate_device_flow(scopes=GRAPH_SCOPES)
    except requests.exceptions.RequestException as error:
        raise CalendarIntegrationError(
            "Could not reach Microsoft to start sign-in."
        ) from error
    if not flow.get("user_code") or not flow.get("device_code"):
        raise CalendarIntegrationError(
            "Microsoft could not start sign-in. Check the client ID and public-client setup."
        )
    flow_id = uuid.uuid4().hex
    status = {
        "state": "pending",
        "verification_uri": flow.get("verification_uri")
        or flow.get("verification_url")
        or "https://microsoft.com/devicelogin",
        "user_code": flow["user_code"],
        "message": flow.get("message", "Enter the code to connect your account."),
        "expires_in": flow.get("expires_in", 900),
    }
    with _flow_lock:
        _outlook_flows[flow_id] = status

    def finish_sign_in():
        try:
            result = app.acquire_token_by_device_flow(flow)
            if result.get("access_token"):
                with _credentials_lock:
                    current = _load_credentials(db_path)
                    if current.get("outlook_client_id") != credentials.get("outlook_client_id"):
                        final = {
                            "state": "error",
                            "message": "The Microsoft app ID changed during sign-in. Please connect Outlook again.",
                        }
                    else:
                        current["outlook_cache"] = cache.serialize()
                        _save_credentials(current, db_path)
                        final = {"state": "connected"}
            else:
                error = result.get("error")
                final = {
                    "state": "error",
                    "message": (
                        "Microsoft sign-in was not completed."
                        if error in ("authorization_declined", "expired_token")
                        else "Microsoft sign-in failed. Check the app registration and try again."
                    ),
                }
        except (OSError, ValueError, CalendarIntegrationError, requests.exceptions.RequestException) as error:
            print("Microsoft device sign-in failed:", error)
            final = {
                "state": "error",
                "message": "Microsoft sign-in failed. Check the app registration and try again.",
            }
        with _flow_lock:
            if flow_id in _outlook_flows:
                _outlook_flows[flow_id].update(final)

    threading.Thread(target=finish_sign_in, daemon=True).start()
    return {"flow_id": flow_id, **status}


def outlook_login_status(flow_id):
    with _flow_lock:
        status = _outlook_flows.get(flow_id)
        if status is None:
            return {"state": "not_found"}
        return dict(status)


def _outlook_access_token(credentials, db_path):
    app, cache = _new_msal_app(credentials, db_path)
    accounts = app.get_accounts()
    if not accounts:
        return None
    try:
        result = app.acquire_token_silent(GRAPH_SCOPES, account=accounts[0])
    except requests.exceptions.RequestException as error:
        raise CalendarIntegrationError(
            "Could not reach Microsoft to refresh the Outlook sign-in."
        ) from error
    if not result or not result.get("access_token"):
        raise CalendarIntegrationError(
            "Microsoft needs you to reconnect Outlook and approve read-only calendar access."
        )
    if cache.has_state_changed:
        with _credentials_lock:
            current = _load_credentials(db_path)
            current["outlook_cache"] = cache.serialize()
            _save_credentials(current, db_path)
    return result["access_token"]


def sync_calendars(db_path=DEFAULT_DB_PATH):
    statuses = connection_status(db_path)
    credentials = _load_credentials(db_path)
    results = {}
    start_at, end_at = _date_range()
    with _sync_lock:
        for provider in ("canvas", "outlook", "ics"):
            if provider == "ics":
                feed_url = credentials.get("ics_url")
                if not feed_url:
                    results[provider] = {
                        "connected": False,
                        "message": "Add a calendar feed link to import your calendar.",
                    }
                    continue
                try:
                    events = _fetch_ics_events(feed_url, start_at, end_at)
                except CalendarIntegrationError as error:
                    results[provider] = {"connected": True, "error": str(error)}
                    continue
            elif provider == "canvas":
                token = credentials.get("canvas_token")
                if not token:
                    results[provider] = {
                        "connected": False,
                        "message": "Connect Canvas to import course deadlines.",
                    }
                    continue
                try:
                    events = _fetch_canvas_events(token, start_at, end_at)
                except CalendarIntegrationError as error:
                    results[provider] = {
                        "connected": bool(statuses[provider]["connected"]),
                        "error": str(error),
                    }
                    continue
            else:
                if not statuses[provider]["connected"]:
                    results[provider] = {
                        "connected": False,
                        "message": "Connect Outlook to import your calendar.",
                    }
                    continue
                try:
                    token = _outlook_access_token(credentials, db_path)
                    if not token:
                        results[provider] = {
                            "connected": False,
                            "message": "Connect Outlook to import your calendar.",
                        }
                        continue
                    events = _fetch_outlook_events(token, start_at, end_at)
                except CalendarIntegrationError as error:
                    results[provider] = {
                        "connected": True,
                        "error": str(error),
                    }
                    continue

            save_calendar_events(provider, events, db_path)
            results[provider] = {
                "connected": True,
                "event_count": len(events),
                "synced_at": datetime.now().astimezone().isoformat(timespec="minutes"),
            }
    return {
        "events": _get_calendar_events(db_path),
        "providers": results,
    }


def _get_calendar_events(db_path):
    from planner import get_calendar_events

    return get_calendar_events("upcoming", db_path)


def disconnect_calendar(provider, db_path=DEFAULT_DB_PATH):
    credential_keys = {
        "canvas": "canvas_token",
        "outlook": "outlook_cache",
        "ics": "ics_url",
    }
    if provider not in credential_keys:
        raise ValueError("Unknown calendar provider.")
    with _credentials_lock:
        credentials = _load_credentials(db_path)
        credentials.pop(credential_keys[provider], None)
        _save_credentials(credentials, db_path)
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        connection.execute("DELETE FROM calendar_events WHERE provider = ?", (provider,))
        connection.commit()
    return connection_status(db_path)
