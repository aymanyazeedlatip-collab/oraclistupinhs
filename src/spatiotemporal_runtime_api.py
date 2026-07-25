from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sqlite3
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
API_VERSION = "1.2.0-clean-transfer"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the latest ORACLIS spatio-temporal result.")
    parser.add_argument("--host", default=os.getenv("ORACLIS_API_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("ORACLIS_API_PORT", "8765")))
    parser.add_argument("--run-dir", default=os.getenv("ORACLIS_RUN_DIR") or None)
    parser.add_argument("--cors-origin", default=os.getenv("ORACLIS_CORS_ORIGIN", "*"))
    return parser.parse_args()


def resolve_run(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    pointer = ROOT / "outputs" / "latest_spatiotemporal_run.txt"
    if pointer.exists():
        raw = pointer.read_text(encoding="utf-8", errors="ignore").strip().strip('"')
        if raw:
            candidates.append(Path(raw))
            candidates.append(ROOT / "outputs" / Path(raw.replace("\\", "/")).name)
    candidates.extend(sorted((ROOT / "outputs").glob("spatiotemporal_run_*"), reverse=True))
    for candidate in candidates:
        if (
            (candidate / "SPATIOTEMPORAL_BAYESIAN_SUCCESS.txt").exists()
            and (candidate / "database" / "oraclis_spatiotemporal.sqlite").exists()
        ):
            return candidate.resolve()
    raise FileNotFoundError(
        "No completed spatio-temporal run was found. Run "
        "RUN_SYSTEM.bat first, or pass --run-dir."
    )


def rows_to_dicts(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    columns = [description[0] for description in cursor.description or []]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


def first(query: dict[str, list[str]], key: str, default: str = "") -> str:
    return query.get(key, [default])[0]


def parse_limit(raw: str, default: int = 200, maximum: int = 5000) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, maximum))


class Handler(BaseHTTPRequestHandler):
    run_dir: Path
    database_path: Path
    cors_origin: str = "*"

    def common_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", self.cors_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Cache-Control", "no-store")

    def send_json(self, payload: Any, status: int = 200) -> None:
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.common_headers()
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.common_headers()
        self.end_headers()
        self.wfile.write(body)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.execute(sql, params)
            return [dict(row) for row in cursor.fetchall()]

    def table_columns(self, table: str) -> list[dict[str, Any]]:
        allowed = {
            "barangays", "municipalities", "adjacency_edges", "forecasts", "alerts",
            "monthly_province_summary", "monthly_municipality_summary",
            "annual_municipality_summary", "red_cluster_events", "metadata",
        }
        if table not in allowed:
            raise ValueError("Unknown or disallowed table")
        return self.query(f"PRAGMA table_info({table})")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.common_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            if path in {"/", "/map"}:
                self.send_file(self.run_dir / "maps" / "ORACLIS_SouthCotabato_Interactive_Forecast_Map.html")
                return

            if path == "/api/health":
                self.send_json({
                    "status": "ok",
                    "api_version": API_VERSION,
                    "run_dir": str(self.run_dir),
                    "database": str(self.database_path),
                })
                return

            if path == "/api/version":
                self.send_json({"api_version": API_VERSION, "project": "ORACLIS South Cotabato"})
                return

            if path == "/api/metadata":
                metadata = self.query("SELECT KEY, VALUE FROM metadata ORDER BY KEY")
                decoded: dict[str, Any] = {}
                for row in metadata:
                    try:
                        decoded[row["KEY"]] = json.loads(row["VALUE"])
                    except Exception:
                        decoded[row["KEY"]] = row["VALUE"]
                self.send_json(decoded)
                return

            if path == "/api/schema":
                table = first(query, "table", "forecasts")
                self.send_json({"table": table, "columns": self.table_columns(table)})
                return

            if path == "/api/dates":
                rows = self.query("SELECT DISTINCT DATE FROM forecasts ORDER BY DATE")
                dates = [row["DATE"] for row in rows]
                self.send_json({"count": len(dates), "items": dates})
                return

            if path == "/api/barangays":
                municipality_code = first(query, "municipality_code")
                sql = (
                    "SELECT PSGC,PROVINCE,PROVINCE_CODE,MUNICIPALITY,MUNICIPALITY_CODE,"
                    "BARANGAY,CALIBRATION_STATUS,AREA_KM2,CENTROID_LON,CENTROID_LAT "
                    "FROM barangays WHERE 1=1"
                )
                params: list[Any] = []
                if municipality_code:
                    sql += " AND MUNICIPALITY_CODE=?"
                    params.append(municipality_code)
                sql += " ORDER BY MUNICIPALITY,BARANGAY"
                rows = self.query(sql, tuple(params))
                self.send_json({"count": len(rows), "items": rows})
                return

            if path == "/api/municipalities":
                rows = self.query("SELECT * FROM municipalities ORDER BY MUNICIPALITY")
                self.send_json({"count": len(rows), "items": rows})
                return

            if path == "/api/forecast":
                date = first(query, "date")
                psgc = first(query, "psgc")
                if not date or not psgc:
                    self.send_json({"error": "date and psgc are required"}, 400)
                    return
                rows = self.query("SELECT * FROM forecasts WHERE DATE=? AND PSGC=? LIMIT 1", (date, psgc))
                self.send_json(rows[0] if rows else {"error": "forecast not found"}, 200 if rows else 404)
                return

            if path in {"/api/parameters", "/api/barangay-details"}:
                date = first(query, "date")
                psgc = first(query, "psgc")
                if not date or not psgc:
                    self.send_json({"error": "date and psgc are required"}, 400)
                    return
                rows = self.query("SELECT * FROM forecasts WHERE DATE=? AND PSGC=? LIMIT 1", (date, psgc))
                self.send_json(rows[0] if rows else {"error": "record not found"}, 200 if rows else 404)
                return

            if path == "/api/snapshot":
                date = first(query, "date")
                if not date:
                    self.send_json({"error": "date is required"}, 400)
                    return
                rows = self.query("SELECT * FROM forecasts WHERE DATE=? ORDER BY PSGC", (date,))
                self.send_json({"date": date, "count": len(rows), "items": rows})
                return

            if path == "/api/ranking":
                date = first(query, "date")
                metric = first(query, "metric", "POSTERIOR_MEAN_CASES").upper()
                limit = parse_limit(first(query, "limit", "199"), default=199, maximum=199)
                allowed_metrics = {
                    "POSTERIOR_MEAN_CASES", "OUTBREAK_PROBABILITY", "HOTSPOT_Z_SCORE",
                    "UPPER_CREDIBLE_CASES", "RED_CLUSTER_SIZE",
                }
                if not date:
                    self.send_json({"error": "date is required"}, 400)
                    return
                if metric not in allowed_metrics:
                    self.send_json({"error": "unsupported metric", "allowed": sorted(allowed_metrics)}, 400)
                    return
                rows = self.query(
                    f"SELECT DATE,PSGC,MUNICIPALITY,MUNICIPALITY_CODE,BARANGAY,{metric} AS VALUE,"
                    "ALERT_LEVEL,AUTOMATIC_OUTBREAK_ALERT,OUTBREAK_ALERT_REASON,RED_CLUSTER_ID,RED_CLUSTER_SIZE "
                    f"FROM forecasts WHERE DATE=? ORDER BY {metric} DESC LIMIT ?",
                    (date, limit),
                )
                self.send_json({"date": date, "metric": metric, "count": len(rows), "items": rows})
                return

            if path == "/api/province-summary":
                date_from = first(query, "date_from")
                date_to = first(query, "date_to")
                sql = "SELECT * FROM monthly_province_summary WHERE 1=1"
                params: list[Any] = []
                if date_from:
                    sql += " AND DATE>=?"
                    params.append(date_from)
                if date_to:
                    sql += " AND DATE<=?"
                    params.append(date_to)
                sql += " ORDER BY DATE"
                rows = self.query(sql, tuple(params))
                self.send_json({"count": len(rows), "items": rows})
                return

            if path == "/api/municipality-summary":
                date = first(query, "date")
                municipality_code = first(query, "municipality_code")
                sql = "SELECT * FROM monthly_municipality_summary WHERE 1=1"
                params: list[Any] = []
                if date:
                    sql += " AND DATE=?"
                    params.append(date)
                if municipality_code:
                    sql += " AND MUNICIPALITY_CODE=?"
                    params.append(municipality_code)
                sql += " ORDER BY DATE,MUNICIPALITY"
                rows = self.query(sql, tuple(params))
                self.send_json({"count": len(rows), "items": rows})
                return

            if path == "/api/alerts":
                date = first(query, "date")
                level = first(query, "level").upper()
                limit = parse_limit(first(query, "limit", "5000"), default=5000, maximum=5000)
                sql = "SELECT * FROM alerts WHERE 1=1"
                params: list[Any] = []
                if date:
                    sql += " AND DATE=?"
                    params.append(date)
                if level:
                    sql += " AND ALERT_LEVEL=?"
                    params.append(level)
                sql += " ORDER BY OUTBREAK_PROBABILITY DESC LIMIT ?"
                params.append(limit)
                rows = self.query(sql, tuple(params))
                self.send_json({"count": len(rows), "items": rows})
                return

            if path == "/api/clusters":
                date = first(query, "date")
                if not date:
                    self.send_json({"error": "date is required"}, 400)
                    return
                rows = self.query(
                    "SELECT DATE,RED_CLUSTER_ID,MAX(RED_CLUSTER_SIZE) AS CLUSTER_SIZE,"
                    "GROUP_CONCAT(BARANGAY || ' (' || MUNICIPALITY || ')', '; ') AS MEMBERS,"
                    "MAX(CASE WHEN RED_CLUSTER_LIKELY_ORIGIN=1 THEN BARANGAY || ' (' || MUNICIPALITY || ')' ELSE NULL END) AS LIKELY_ORIGIN,"
                    "SUM(POSTERIOR_MEAN_CASES) AS PROJECTED_CASES,MAX(OUTBREAK_PROBABILITY) AS MAX_OUTBREAK_PROBABILITY,"
                    "MAX(RED_CLUSTER_OUTBREAK_ONSET) AS NEW_CLUSTER_ONSET "
                    "FROM forecasts WHERE DATE=? AND RED_CLUSTER_ID>0 "
                    "GROUP BY DATE,RED_CLUSTER_ID ORDER BY RED_CLUSTER_ID",
                    (date,),
                )
                self.send_json({"date": date, "count": len(rows), "items": rows})
                return

            if path == "/api/timeline":
                psgc = first(query, "psgc")
                if not psgc:
                    self.send_json({"error": "psgc is required"}, 400)
                    return
                rows = self.query("SELECT * FROM forecasts WHERE PSGC=? ORDER BY DATE", (psgc,))
                self.send_json({"psgc": psgc, "count": len(rows), "items": rows})
                return

            if path == "/api/geometry/barangays":
                self.send_file(self.run_dir / "maps" / "south_cotabato_barangays_with_status.geojson")
                return
            if path == "/api/geometry/municipalities":
                self.send_file(self.run_dir / "maps" / "south_cotabato_municipality_boundaries.geojson")
                return
            if path == "/api/geometry/province":
                candidates = [
                    self.run_dir / "maps" / "south_cotabato_province_boundary.geojson",
                    self.run_dir / "maps" / "south_cotabato_province.geojson",
                ]
                match = next((candidate for candidate in candidates if candidate.exists()), None)
                if match is None:
                    self.send_json({"error": "province geometry export not found"}, 404)
                else:
                    self.send_file(match)
                return

            if path.startswith("/files/"):
                relative = Path(path[len("/files/"):])
                candidate = (self.run_dir / relative).resolve()
                if candidate != self.run_dir and self.run_dir not in candidate.parents:
                    self.send_error(HTTPStatus.FORBIDDEN, "Invalid path")
                    return
                self.send_file(candidate)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
        except ValueError as exc:
            self.send_json({"error": "ValueError", "message": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": type(exc).__name__, "message": str(exc)}, 500)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[ORACLIS API] {self.address_string()} - {format % args}")


def main() -> int:
    args = parse_args()
    run_dir = resolve_run(args.run_dir)
    Handler.run_dir = run_dir
    Handler.database_path = run_dir / "database" / "oraclis_spatiotemporal.sqlite"
    Handler.cors_origin = args.cors_origin
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ORACLIS development API v{API_VERSION}: http://{args.host}:{args.port}")
    print(f"Interactive map: http://{args.host}:{args.port}/map")
    print(f"CORS origin: {args.cors_origin}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
