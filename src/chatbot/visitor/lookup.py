"""IP -> ISP / location (DB-IP Lite, local, free) -> company (ipinfo.io, only with a token).

IP Geolocation by DB-IP (https://db-ip.com), licensed CC BY 4.0. Attribution is required
wherever the data is shown; see README.
"""

import gzip
import logging
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from chatbot.config import Settings
from chatbot.visitor.ip import is_public

log = logging.getLogger(__name__)

DBIP_URL = "https://download.db-ip.com/free/dbip-{kind}-lite-{ym}.mmdb.gz"
CACHE_TTL_S = 24 * 3600


@dataclass
class VisitorInfo:
    isp: str | None = None
    asn: int | None = None
    company: str | None = None
    company_domain: str | None = None
    country: str | None = None
    region: str | None = None
    city: str | None = None
    status: str = "ok"  # ok | private | unavailable | error

    def as_dict(self) -> dict:
        return asdict(self)


class GeoDatabases:
    """DB-IP Lite ASN + City databases, downloaded on first use and refreshed monthly."""

    def __init__(self, folder: Path, auto_download: bool = True) -> None:
        self.folder = folder
        self.auto_download = auto_download
        self._readers: dict[str, object] = {}
        self._lock = threading.Lock()

    def _path(self, kind: str) -> Path:
        return self.folder / f"dbip-{kind}-lite.mmdb"

    def _download(self, kind: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC)
        prev = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
        for ym in (now.strftime("%Y-%m"), prev):  # this month may not be published yet
            url = DBIP_URL.format(kind=kind, ym=ym)
            tmp = self.folder / f"{kind}.mmdb.gz.part"
            try:
                with httpx.stream("GET", url, timeout=120, follow_redirects=True) as r:
                    if r.status_code != 200:
                        continue
                    with tmp.open("wb") as f:
                        for chunk in r.iter_bytes():
                            f.write(chunk)
                with gzip.open(tmp, "rb") as src, self._path(kind).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                log.info("downloaded DB-IP %s database (%s)", kind, ym)
                return
            finally:
                tmp.unlink(missing_ok=True)
        raise RuntimeError(f"could not download DB-IP {kind} database")

    def reader(self, kind: str):
        import maxminddb

        with self._lock:
            if kind in self._readers:
                return self._readers[kind]
            path = self._path(kind)
            stale = path.exists() and time.time() - path.stat().st_mtime > 35 * 86400
            if (not path.exists() or stale) and self.auto_download:
                try:
                    self._download(kind)
                except Exception:
                    log.exception("DB-IP %s download failed", kind)
            if not path.exists():
                return None
            self._readers[kind] = maxminddb.open_database(str(path))
            return self._readers[kind]

    def warm(self) -> None:
        """Download/open both databases (call in a background thread at startup)."""
        self.reader("asn")
        self.reader("city")


def _name(node: dict | None) -> str | None:
    return (node or {}).get("names", {}).get("en") if node else None


class IpLookup:
    def __init__(self, settings: Settings, geo: GeoDatabases | None = None, http=None) -> None:
        self.s = settings
        self.geo = geo or GeoDatabases(settings.geoip_dir, settings.geoip_auto_download)
        self.http = http or httpx.Client(timeout=settings.ip_lookup_timeout)
        self._cache: dict[str, tuple[float, VisitorInfo]] = {}

    def lookup(self, ip: str | None, headers: dict[str, str] | None = None) -> VisitorInfo:
        if not ip or not is_public(ip):
            return VisitorInfo(status="private")
        hit = self._cache.get(ip)
        if hit and time.time() - hit[0] < CACHE_TTL_S:
            return hit[1]

        info = VisitorInfo()
        try:
            self._dbip(ip, info)
        except Exception:
            log.exception("DB-IP lookup failed for %s", ip)
            info.status = "error"
        self._lb_geo_headers(headers or {}, info)
        if self.s.ipinfo_token and self.s.ipinfo_token.get_secret_value():
            self._ipinfo(ip, info)
        if info.status == "ok" and not (info.isp or info.country):
            info.status = "unavailable"
        self._cache[ip] = (time.time(), info)
        return info

    def _dbip(self, ip: str, info: VisitorInfo) -> None:
        asn_db, city_db = self.geo.reader("asn"), self.geo.reader("city")
        if asn_db is not None:
            rec = asn_db.get(ip) or {}
            info.asn = rec.get("autonomous_system_number")
            info.isp = rec.get("autonomous_system_organization")
        if city_db is not None:
            rec = city_db.get(ip) or {}
            info.city = _name(rec.get("city"))
            info.country = _name(rec.get("country"))
            subs = rec.get("subdivisions") or []
            info.region = _name(subs[0]) if subs else None

    def _lb_geo_headers(self, headers: dict[str, str], info: VisitorInfo) -> None:
        """GCP load balancer custom headers (X-Client-City etc.), if configured, win."""
        h = {k.lower(): v for k, v in headers.items()}
        info.city = h.get("x-client-city") or info.city
        info.region = h.get("x-client-region-subdivision") or info.region
        info.country = h.get("x-client-region") or info.country

    def _ipinfo(self, ip: str, info: VisitorInfo) -> None:
        """Company name. Only available on ipinfo plans that include company data."""
        try:
            r = self.http.get(
                f"https://ipinfo.io/{ip}",
                headers={"Authorization": f"Bearer {self.s.ipinfo_token.get_secret_value()}"},
            )
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001 - optional enrichment
            log.warning("ipinfo lookup failed for %s: %s", ip, e)
            return
        company = data.get("company") or {}
        info.company = company.get("name") or info.company
        info.company_domain = company.get("domain") or info.company_domain
        if not info.isp and data.get("org"):  # "AS812 Rogers Communications"
            parts = data["org"].split(" ", 1)
            info.isp = parts[1] if len(parts) == 2 and parts[0].startswith("AS") else data["org"]
