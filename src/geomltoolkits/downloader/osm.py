import asyncio
import io
import json
import os
import time
import zipfile
from typing import Any

import aiohttp

from .._logging import get_logger
from ..geometry.crs import detect_and_ensure_4326_geometry, reproject_geojson
from ..geometry.tiles import check_geojson_geom, load_geometry, split_geojson_by_tiles

log = get_logger(__name__)

RAW_DATA_API_URL = "https://api-prod.raw-data.hotosm.org/v1"
POSTPASS_URL = "https://postpass.geofabrik.de/api/interpreter"
USER_AGENT = "geomltoolkits (https://github.com/kshitijrajsharma/geoml-toolkits)"
RETRY_STATUSES = {429, 500, 502, 503, 504}
RETRY_WAIT_SECONDS = 2.0
POLL_SECONDS = 2.0
# Celery task states that end without a result.
FAILED_STATES = ("FAILURE", "REVOKED")

GEOMETRY_TYPES = ("point", "line", "polygon")

TagValue = bool | str | list[str]
TagRule = dict[str, TagValue]


def _valid_value(value: object) -> bool:
    if isinstance(value, bool | str):
        return True
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) for item in value)


def _check_rules(tags: list[TagRule]) -> None:
    if not isinstance(tags, list) or not tags or not all(isinstance(rule, dict) for rule in tags):
        raise ValueError("tags must be a non-empty list of rules (dicts)")
    for rule in tags:
        if not all(_valid_value(value) for value in rule.values()):
            raise ValueError(f"rule {rule} has a value that is not true, false, a string or a non-empty string list")
        if not any(value is not False for value in rule.values()):
            raise ValueError(f"rule {rule} needs a key that is not false")


def tags_match(feature_tags: dict[str, str], tags: list[TagRule]) -> bool:
    """True when the tags match any rule."""

    def holds(key: str, value: TagValue) -> bool:
        if value is False:
            return key not in feature_tags
        if value is True:
            return key in feature_tags
        allowed = [value] if isinstance(value, str) else value
        return feature_tags.get(key) in allowed

    return any(all(holds(key, value) for key, value in rule.items()) for rule in tags)


def raw_data_filters(tags: list[TagRule]) -> dict[str, Any]:
    """Raw Data API filters for the keys and values the rules name; `tags_match` applies the rules after."""
    _check_rules(tags)
    join_or: dict[str, list[str]] = {}
    for rule in tags:
        for key, value in rule.items():
            if value is False:
                continue
            if value is True or join_or.get(key) == []:
                join_or[key] = []
            else:
                values = [value] if isinstance(value, str) else value
                join_or[key] = sorted({*join_or.get(key, []), *values})
    return {"tags": {"all_geometry": {"join_or": join_or}}}


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def postpass_sql(tags: list[TagRule], geometry: dict[str, Any], geometry_type: str) -> str:
    """Postpass query; a polygon query also takes closed lines, as Postpass keeps some closed ways as lines."""
    _check_rules(tags)
    if geometry_type not in GEOMETRY_TYPES:
        raise ValueError(f"geometry_type must be among {GEOMETRY_TYPES}, got {geometry_type!r}")

    def clause(key: str, value: TagValue) -> str:
        if value is False:
            return f"NOT tags ? {_sql_string(key)}"
        if value is True:
            return f"tags ? {_sql_string(key)}"
        values = [value] if isinstance(value, str) else value
        return f"tags->>{_sql_string(key)} IN ({', '.join(_sql_string(item) for item in values)})"

    rules = " OR ".join("(" + " AND ".join(clause(k, v) for k, v in rule.items()) + ")" for rule in tags)
    aoi = f"ST_SetSRID(ST_GeomFromGeoJSON({_sql_string(json.dumps(geometry))}), 4326)"
    where = f"({rules}) AND ST_Intersects(geom, {aoi})"
    query = f"SELECT osm_type, osm_id, tags, geom FROM postpass_{geometry_type} WHERE {where}"
    if geometry_type != "polygon":
        return query
    closed_lines = (
        "SELECT osm_type, osm_id, tags, ST_Multi(ST_MakePolygon(ST_GeometryN(geom, 1))) AS geom FROM postpass_line "
        f"WHERE {where} AND osm_type = 'W' "
        "AND ST_NumGeometries(geom) = 1 AND ST_IsClosed(geom) AND ST_NPoints(geom) > 3 "
        # OFFSET 0 keeps the planner from running ST_MakePolygon before the closed-ring checks.
        "OFFSET 0"
    )
    return f"{query} UNION ALL SELECT * FROM ({closed_lines}) AS closed_lines"


class OSMDownloadError(RuntimeError):
    """An OSM source failed, or answered with something unexpected."""


async def _fetch(session: aiohttp.ClientSession, method: str, url: str, deadline: float, **kwargs: Any) -> bytes:
    """Body of a 2xx answer; 429, 500, 502, 503, 504, connection errors and timeouts are retried until ``deadline``."""
    wait = RETRY_WAIT_SECONDS
    while True:
        try:
            async with session.request(method, url, **kwargs) as response:
                body = await response.read()
                if response.status < 300:
                    return body
                if response.status not in RETRY_STATUSES:
                    text = body[:500].decode(errors="replace")
                    raise OSMDownloadError(f"{url} returned HTTP {response.status}: {text}")
                problem = f"HTTP {response.status}"
        # A dropped or timed-out connection is retried like a 5xx.
        except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as error:
            problem = repr(error)
        if time.monotonic() + wait > deadline:
            raise OSMDownloadError(f"{url} still failed at the deadline: {problem}")
        await asyncio.sleep(wait)
        wait = min(wait * 2, 60)


def _json(body: bytes, url: str) -> Any:
    try:
        return json.loads(body)
    except ValueError as error:
        raise OSMDownloadError(f"{url} did not answer with JSON") from error


def _session(**kwargs: Any) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}, **kwargs)


async def _postpass_features(
    api_url: str, tags: list[TagRule], geometry: dict[str, Any], geometry_types: list[str], timeout_seconds: int
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_seconds
    async with _session(timeout=aiohttp.ClientTimeout(total=timeout_seconds)) as session:
        for geometry_type in geometry_types:
            sql = postpass_sql(tags, geometry, geometry_type)
            body = await _fetch(session, "POST", api_url, deadline, data={"data": sql})
            answer = _json(body, api_url)
            if not isinstance(answer, dict) or not isinstance(answer.get("features"), list):
                raise OSMDownloadError(f"{api_url} did not answer with a FeatureCollection")
            features.extend(answer["features"])
    return {"type": "FeatureCollection", "features": features}


class RawDataAPI:
    """Client for interacting with the HOT Raw Data API."""

    def __init__(self, base_api_url: str = RAW_DATA_API_URL, max_wait_seconds: int = 600):
        self.base_api_url = base_api_url
        self.deadline = time.monotonic() + max_wait_seconds
        self.headers = {
            "accept": "application/json",
            "Content-Type": "application/json",
            "Referer": "geomltoolkits-python-lib",
        }

    async def request_snapshot(
        self,
        geometry: dict[str, Any],
        feature_type: str = "building",
        geometry_types: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        use_st_within: bool = True,
    ) -> dict[str, Any]:
        """Request a snapshot of OSM data for a given geometry.

        ``filters``, when provided, replaces the auto-built ``tags.all_geometry.join_or``
        block. Use it to drive the raw-data API directly with multi-tag /
        per-geometry filters, e.g.
        ``{"tags": {"polygon": {"join_or": {"building": [], "amenity": ["hospital"]}}}}``.
        When ``filters`` is None, the body falls back to a single
        ``{feature_type: []}`` join_or for back-compat.

        ``use_st_within``: True keeps only features
        entirely inside ``geometry``, False also keeps features crossing its boundary.
        """
        if geometry_types is None:
            geometry_types = ["polygon"]
        if filters is None:
            filters = {"tags": {"all_geometry": {"join_or": {feature_type: []}}}}

        payload = {
            "fileName": "geomltoolkits",
            "geometry": geometry,
            "filters": filters,
            "geometryType": geometry_types,
            "useStWithin": use_st_within,
        }

        url = f"{self.base_api_url}/snapshot/"
        async with _session() as session:
            body = await _fetch(session, "POST", url, self.deadline, data=json.dumps(payload), headers=self.headers)
        return _json(body, url)

    async def poll_task_status(
        self,
        task_link: str,
        max_wait_seconds: int = 600,
    ) -> dict[str, Any]:
        """Poll the API for task completion with a timeout."""
        deadline = min(self.deadline, time.monotonic() + max_wait_seconds)
        url = f"{self.base_api_url}{task_link}"
        async with _session() as session:
            while time.monotonic() < deadline:
                res = _json(await _fetch(session, "GET", url, deadline, headers=self.headers), url)
                if not isinstance(res, dict) or "status" not in res:
                    raise OSMDownloadError(f"{url} answered without a task status")
                if res["status"] == "SUCCESS" or res["status"] in FAILED_STATES:
                    return res
                await asyncio.sleep(POLL_SECONDS)

        raise TimeoutError(f"Task did not complete within {max_wait_seconds} seconds")

    async def download_snapshot(self, download_url: str) -> dict[str, Any]:
        """Download and extract snapshot data from the provided URL."""
        async with _session() as session:
            data = await _fetch(session, "GET", download_url, self.deadline, headers=self.headers)
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zip_ref, zip_ref.open("geomltoolkits.geojson") as file:
                return json.load(file)
        except (zipfile.BadZipFile, KeyError, ValueError) as error:
            raise OSMDownloadError(f"{download_url} is not a zip holding geomltoolkits.geojson") from error

    async def last_updated(self) -> str:
        """Get the last updated timestamp from the API."""
        url = f"{self.base_api_url}/status"
        async with _session() as session:
            response_data = _json(await _fetch(session, "GET", url, self.deadline, headers=self.headers), url)
        if not isinstance(response_data, dict) or "lastUpdated" not in response_data:
            raise OSMDownloadError(f"{url} answered without lastUpdated")
        return response_data["lastUpdated"]


async def download_osm_data(
    geojson: str | dict | None = None,
    bbox: list[float] | None = None,
    api_url: str | None = None,
    feature_type: str = "building",
    geometry_types: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    use_st_within: bool = False,
    source: str = "rawdata",
    tags: list[TagRule] | None = None,
    dump_results: bool = False,
    out: str | None = None,
    split_output_by_tiles: bool = False,
    split_prefix: str = "OAM",
    crs: str = "4326",
    burn_splits_to_raster: bool = False,
    burn_value: int = 255,
    max_wait_seconds: int = 600,
) -> dict[str, Any] | str:
    """Download OSM data for a given geometry from the HOT Raw Data API or Postpass.

    ``source``: ``rawdata`` (HOT Raw Data API) or ``postpass`` (Postpass);
    ``api_url`` defaults to that source's public endpoint.

    ``tags``: rules that select features, e.g.
    ``[{"highway": True, "surface": ["paved", "asphalt"]}, {"building": "school", "disused:amenity": False}]``.
    Keys in one rule must all hold; a feature matching any rule is kept. A value is True
    (any value), a string or a list of strings (one of them), or False (the key is absent).
    Defaults to ``[{feature_type: True}]`` when ``filters`` is unset.

    ``filters``: a raw-data API ``filters`` body block, sent as given; rawdata only, and not
    together with ``tags``.

    ``use_st_within``: rawdata only. False returns every feature intersecting the geometry;
    True only those entirely inside it. Postpass always returns intersecting features.

    ``max_wait_seconds``: total time for the request, its retries and the export, before
    ``OSMDownloadError``.
    """
    if source not in ("rawdata", "postpass"):
        raise ValueError(f"source must be rawdata or postpass, got {source!r}")
    if filters is not None and (tags is not None or source != "rawdata"):
        raise ValueError("filters works only with source=rawdata and without tags")
    if filters is None and tags is None:
        tags = [{feature_type: True}]
    if tags is not None:
        _check_rules(tags)
    if geometry_types is None:
        geometry_types = ["polygon"]
    if not set(geometry_types) <= set(GEOMETRY_TYPES):
        raise ValueError(f"geometry_types must be among {GEOMETRY_TYPES}, got {geometry_types}")

    if geojson is not None:
        geometry = detect_and_ensure_4326_geometry(geojson)
    else:
        geometry = check_geojson_geom(load_geometry(bbox=bbox))

    if source == "postpass":
        result_geojson = await _postpass_features(
            api_url or POSTPASS_URL, tags or [], check_geojson_geom(geometry), geometry_types, max_wait_seconds
        )
    else:
        result_geojson = await _raw_data_features(
            api_url or RAW_DATA_API_URL, geometry, tags, filters, geometry_types, use_st_within, max_wait_seconds
        )
    if tags is not None:
        result_geojson["features"] = [
            feature for feature in result_geojson["features"] if tags_match(feature["properties"]["tags"], tags)
        ]

    if crs != "4326":
        log.info(f"Reprojecting output from EPSG:4326 to EPSG:{crs}...")
        result_geojson = reproject_geojson(result_geojson, crs)

    if dump_results and out:
        os.makedirs(out, exist_ok=True)
        output_path = os.path.join(out, "osm-result.geojson")
        log.info(f"Saving GeoJSON data (EPSG:{crs}) to: {output_path}")

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result_geojson, f)

        if split_output_by_tiles and isinstance(geojson, str):
            split_dir = os.path.join(out, "split")
            log.info(f"Splitting GeoJSON by tiles to: {split_dir}")
            os.makedirs(split_dir, exist_ok=True)
            split_geojson_by_tiles(
                output_path,
                geojson,
                split_dir,
                prefix=split_prefix,
                burn_to_raster=burn_splits_to_raster,
                burn_value=burn_value,
            )
        return out

    return result_geojson


async def _raw_data_features(
    api_url: str,
    geometry: dict[str, Any],
    tags: list[TagRule] | None,
    filters: dict[str, Any] | None,
    geometry_types: list[str],
    use_st_within: bool,
    max_wait_seconds: int,
) -> dict[str, Any]:
    api = RawDataAPI(api_url, max_wait_seconds)
    log.info(f"OSM Data Last Updated: {await api.last_updated()}")
    task_response = await api.request_snapshot(
        geometry,
        geometry_types=geometry_types,
        filters=filters if filters is not None else raw_data_filters(tags or []),
        use_st_within=use_st_within,
    )
    task_link = task_response.get("track_link") if isinstance(task_response, dict) else None
    if not task_link:
        raise OSMDownloadError("No task link found in API response")

    result = await api.poll_task_status(task_link, max_wait_seconds)
    download_url = (result.get("result") or {}).get("download_url") if result["status"] == "SUCCESS" else None
    if download_url:
        return await api.download_snapshot(download_url)
    raise OSMDownloadError(f"Task failed with status: {result['status']}")
