import io
import json
import socket
import unittest
import unittest.mock
import zipfile

from aiohttp import web
from aiohttp.test_utils import TestServer

from geomltoolkits.downloader import osm

AOI = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
PAVED_ROADS = [{"highway": True, "surface": ["paved", "asphalt"]}, {"building": "school", "disused": False}]


def _feature(tags: dict[str, str]) -> dict:
    return {"type": "Feature", "properties": {"tags": tags}, "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}}


class TestTagRules(unittest.TestCase):
    def test_tags_match(self):
        cases = [
            ({"highway": "primary", "surface": "asphalt"}, True),
            ({"highway": "primary", "surface": "gravel"}, False),
            ({"highway": "primary"}, False),
            ({"building": "school"}, True),
            ({"building": "school", "disused": "yes"}, False),
            ({"building": "house"}, False),
        ]
        for tags, expected in cases:
            with self.subTest(tags=tags):
                self.assertIs(osm.tags_match(tags, PAVED_ROADS), expected)

    def test_raw_data_filters_ask_for_every_wanted_key(self):
        self.assertEqual(
            osm.raw_data_filters([*PAVED_ROADS, {"surface": "concrete"}]),
            {
                "tags": {
                    "all_geometry": {
                        "join_or": {"highway": [], "surface": ["asphalt", "concrete", "paved"], "building": ["school"]}
                    }
                }
            },
        )

    def test_postpass_sql(self):
        sql = osm.postpass_sql([{"name": "O'Brien", "area": False}], AOI, "line")
        self.assertIn("FROM postpass_line", sql)
        self.assertIn("(tags->>'name' IN ('O''Brien') AND NOT tags ? 'area')", sql)
        self.assertIn("ST_Intersects(geom, ST_SetSRID(ST_GeomFromGeoJSON(", sql)

    def test_postpass_polygons_take_closed_lines(self):
        sql = osm.postpass_sql([{"barrier": True}], AOI, "polygon")
        self.assertIn("FROM postpass_polygon WHERE", sql)
        self.assertIn("FROM postpass_line WHERE", sql)
        self.assertIn("ST_IsClosed(geom)", sql)
        self.assertIn("osm_type = 'W'", sql)
        self.assertNotIn("UNION", osm.postpass_sql([{"barrier": True}], AOI, "line"))

    def test_postpass_sql_rejects_an_unknown_geometry_type(self):
        with self.assertRaisesRegex(ValueError, "geometry_type"):
            osm.postpass_sql([{"building": True}], AOI, "point; DROP")

    def test_invalid_rules_are_rejected(self):
        for tags in ([], [{"area": False}], [{"surface": []}], {"highway": True}, [{"highway": None}]):
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                osm.postpass_sql(tags, AOI, "line")


class TestSources(unittest.IsolatedAsyncioTestCase):
    async def test_postpass_queries_each_geometry_type_and_applies_rules(self):
        queries: list[str] = []

        async def interpreter(request: web.Request) -> web.Response:
            queries.append((await request.post())["data"])
            features = [_feature({"highway": "primary", "surface": "asphalt"}), _feature({"highway": "track"})]
            return web.json_response({"type": "FeatureCollection", "features": features})

        app = web.Application()
        app.router.add_post("/api/interpreter", interpreter)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)

        result = await osm.download_osm_data(
            geojson=AOI,
            source="postpass",
            api_url=f"http://{server.host}:{server.port}/api/interpreter",
            tags=PAVED_ROADS,
            geometry_types=["line", "polygon"],
        )
        tables = [query.split(" WHERE ")[0].split(" FROM ")[1] for query in queries]
        self.assertEqual(tables, ["postpass_line", "postpass_polygon"])
        aoi = queries[0].split("ST_GeomFromGeoJSON('")[1].split("')")[0]
        self.assertEqual(json.loads(aoi)["type"], "Polygon")
        self.assertEqual(len(result["features"]), 2)
        self.assertTrue(all(f["properties"]["tags"]["highway"] == "primary" for f in result["features"]))

    async def test_postpass_reports_http_errors(self):
        async def interpreter(request: web.Request) -> web.Response:
            return web.Response(status=400, text="syntax error")

        app = web.Application()
        app.router.add_post("/", interpreter)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)

        with self.assertRaisesRegex(RuntimeError, "HTTP 400: syntax error"):
            await osm.download_osm_data(geojson=AOI, source="postpass", api_url=str(server.make_url("/")))

    async def test_raw_data_default_request_and_rule_filtering(self):
        bodies: list[dict] = []
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as bundle:
            features = [_feature({"building": "yes"}), _feature({"amenity": "school"})]
            bundle.writestr("geomltoolkits.geojson", json.dumps({"type": "FeatureCollection", "features": features}))

        async def snapshot(request: web.Request) -> web.Response:
            bodies.append(await request.json())
            return web.json_response({"track_link": "/tasks/x"})

        async def task(request: web.Request) -> web.Response:
            url = str(request.url.with_path("/x.zip"))
            return web.json_response({"status": "SUCCESS", "result": {"download_url": url}})

        app = web.Application()
        app.router.add_get("/status", lambda request: web.json_response({"lastUpdated": "2026-01-01"}))
        app.router.add_post("/snapshot/", snapshot)
        app.router.add_get("/tasks/x", task)
        app.router.add_get("/x.zip", lambda request: web.Response(body=archive.getvalue()))
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)

        result = await osm.download_osm_data(geojson=AOI, api_url=str(server.make_url("")).rstrip("/"))
        self.assertEqual(bodies[0]["filters"], {"tags": {"all_geometry": {"join_or": {"building": []}}}})
        self.assertIs(bodies[0]["useStWithin"], False)
        self.assertEqual(bodies[0]["geometryType"], ["polygon"])
        self.assertEqual([f["properties"]["tags"] for f in result["features"]], [{"building": "yes"}])

    async def test_bad_arguments_are_rejected(self):
        cases = [
            ({"source": "postpass", "filters": {"tags": {}}}, "only with source=rawdata"),
            ({"source": "postpass", "geometry_types": ["linestring"]}, "geometry_types must be among"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                await osm.download_osm_data(geojson=AOI, **kwargs)


class TestRawDataFailures(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patches = [
            unittest.mock.patch.object(osm, "RETRY_WAIT_SECONDS", 0.01),
            unittest.mock.patch.object(osm, "POLL_SECONDS", 0.01),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.requests: list[web.Request] = []
        self.snapshot_answers: list[web.Response] = []
        self.task_answers: list[dict] = []
        self.download = _zip([_feature({"building": "yes"})])

        async def status(request: web.Request) -> web.Response:
            self.requests.append(request)
            return web.json_response({"lastUpdated": "2026-01-01"})

        async def snapshot(request: web.Request) -> web.Response:
            self.requests.append(request)
            self.bodies.append(await request.json())
            return self.snapshot_answers.pop(0) if self.snapshot_answers else web.json_response({"track_link": "/t"})

        async def task(request: web.Request) -> web.Response:
            answer = self.task_answers.pop(0) if self.task_answers else {"status": "SUCCESS"}
            if answer["status"] == "SUCCESS":
                answer = {"status": "SUCCESS", "result": {"download_url": str(request.url.with_path("/x.zip"))}}
            return web.json_response(answer)

        self.bodies: list[dict] = []
        app = web.Application()
        app.router.add_get("/status", status)
        app.router.add_post("/snapshot/", snapshot)
        app.router.add_get("/t", task)
        app.router.add_get("/x.zip", lambda request: web.Response(body=self.download))
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.url = str(self.server.make_url("")).rstrip("/")

    async def test_a_failed_task_ends_the_poll(self):
        for state in ("FAILURE", "REVOKED"):
            self.task_answers = [{"status": "PENDING"}, {"status": state}]
            with self.subTest(state=state), self.assertRaisesRegex(osm.OSMDownloadError, f"status: {state}"):
                await osm.download_osm_data(geojson=AOI, api_url=self.url, max_wait_seconds=5)

    async def test_rate_limits_and_server_errors_are_retried(self):
        self.snapshot_answers = [web.Response(status=429), web.Response(status=503)]
        result = await osm.download_osm_data(geojson=AOI, api_url=self.url)
        self.assertEqual(len(self.bodies), 3)
        self.assertEqual(len(result["features"]), 1)

    async def test_retries_stop_at_the_deadline(self):
        self.snapshot_answers = [web.Response(status=503) for _ in range(1000)]
        with self.assertRaisesRegex(osm.OSMDownloadError, "still failed at the deadline: HTTP 503"):
            await osm.download_osm_data(geojson=AOI, api_url=self.url, max_wait_seconds=1)

    async def test_refused_connections_are_retried_until_the_deadline(self):
        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{closed.getsockname()[1]}"
        with self.assertRaisesRegex(osm.OSMDownloadError, "still failed at the deadline: ClientConnectorError"):
            await osm.download_osm_data(geojson=AOI, api_url=url, max_wait_seconds=1)

    async def test_client_errors_are_not_retried(self):
        self.snapshot_answers = [web.Response(status=406, text="Area too large")]
        with self.assertRaisesRegex(osm.OSMDownloadError, "HTTP 406: Area too large"):
            await osm.download_osm_data(geojson=AOI, api_url=self.url)
        self.assertEqual(len(self.bodies), 1)

    async def test_unexpected_answers_raise_the_download_error(self):
        cases = [
            ("snapshot", web.Response(text="<html>gateway</html>"), "did not answer with JSON"),
            ("snapshot", web.json_response({"detail": "x"}), "No task link"),
            ("download", b"not a zip", "is not a zip"),
        ]
        for where, answer, message in cases:
            if where == "snapshot":
                self.snapshot_answers = [answer]
            else:
                self.download = answer
            with self.subTest(message=message), self.assertRaisesRegex(osm.OSMDownloadError, message):
                await osm.download_osm_data(geojson=AOI, api_url=self.url)

    async def test_requests_carry_the_user_agent(self):
        await osm.download_osm_data(geojson=AOI, api_url=self.url)
        self.assertTrue(self.requests)
        self.assertTrue(all(r.headers["User-Agent"] == osm.USER_AGENT for r in self.requests))

    async def test_far_apart_areas_are_sent_as_one_multipolygon(self):
        far = {"type": "MultiPolygon", "coordinates": [AOI["coordinates"], [[[5, 5], [6, 5], [6, 6], [5, 6], [5, 5]]]]}
        await osm.download_osm_data(geojson=far, api_url=self.url)
        sent = self.bodies[0]["geometry"]["features"][0]["geometry"]
        self.assertEqual(sent["type"], "MultiPolygon")
        self.assertEqual(len(sent["coordinates"]), 2)


def _zip(features: list[dict]) -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("geomltoolkits.geojson", json.dumps({"type": "FeatureCollection", "features": features}))
    return archive.getvalue()
