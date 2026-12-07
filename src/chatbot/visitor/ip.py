"""Work out the visitor's real IP behind GCP load balancers / Cloud Run or Cloudflare."""

import ipaddress
from collections.abc import Mapping

# https://www.cloudflare.com/ips/ (override with care; Cloudflare rarely changes these)
CLOUDFLARE_RANGES = [
    ipaddress.ip_network(n)
    for n in (
        "173.245.48.0/20", "103.21.244.0/22", "103.22.200.0/22", "103.31.4.0/22",
        "141.101.64.0/18", "108.162.192.0/18", "190.93.240.0/20", "188.114.96.0/20",
        "197.234.240.0/22", "198.41.128.0/17", "162.158.0.0/15", "104.16.0.0/13",
        "104.24.0.0/14", "172.64.0.0/13", "131.0.72.0/22",
        "2400:cb00::/32", "2606:4700::/32", "2803:f800::/32", "2405:b500::/32",
        "2405:8100::/32", "2a06:98c0::/29", "2c0f:f248::/32",
    )
]  # fmt: skip


def _valid(ip: str | None) -> str | None:
    if not ip:
        return None
    try:
        return str(ipaddress.ip_address(ip.strip()))
    except ValueError:
        return None


def _from_cloudflare(peer: str | None) -> bool:
    try:
        addr = ipaddress.ip_address(peer or "")
    except ValueError:
        return False
    return any(addr in net for net in CLOUDFLARE_RANGES)


def client_ip(headers: Mapping[str, str], peer: str | None, mode: str, hops: int = 1) -> str | None:
    """Return the visitor IP.

    - none: the socket peer (local dev, or a server hit directly).
    - gcp: X-Forwarded-For, counted `hops` entries from the RIGHT. Proxies append to the
      right, so the right-hand entries are trustworthy while the left can be spoofed by
      the client. External Application Load Balancer => hops=2 (client, LB); plain Cloud
      Run => hops=1. Confirm with /internal/whoami on the first deploy.
    - cloudflare: CF-Connecting-IP, but only when the request really comes from Cloudflare.
    """
    h = {k.lower(): v for k, v in headers.items()}
    if mode == "cloudflare":
        if _from_cloudflare(peer):
            return _valid(h.get("cf-connecting-ip")) or _valid(peer)
        return _valid(peer)
    if mode == "gcp":
        chain = [x.strip() for x in h.get("x-forwarded-for", "").split(",") if x.strip()]
        if len(chain) >= hops:
            return _valid(chain[-hops]) or _valid(peer)
        return _valid(chain[0]) if chain else _valid(peer)
    return _valid(peer)


def is_public(ip: str | None) -> bool:
    try:
        return ipaddress.ip_address(ip or "").is_global
    except ValueError:
        return False
