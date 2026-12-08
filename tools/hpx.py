"""12-07 hot-plug front proxy: public port -> backend vLLM port, so a backend restart (cold config change) never
returns an error to clients: while the control file says hold, or while the backend is down, new requests WAIT (up to
HOLD_MAX_S) and go through once it is back. In-flight streams pass through untouched (streaming chunk relay).

usage: hpx.py LISTEN_PORT BACKEND_PORT CTL_JSON        (CTL_JSON: {"hold": bool, "hold_max_s": 900}, polled every 0.5 s)
GET /hpx/status (from localhost) -> {"inflight", "held", "hold", "backend_up", "served", "errors", "gen_inflight", "rejected"}
12-07j admission cap (owner: "队列与最大有效并发数量等大"): <inst>.limit.json next to CTL_JSON, {"max_inflight": N} (re-read
every 0.5 s, 0/absent = no cap). Generation requests beyond N in flight (running + queued in vLLM) get 429 at once.
"""
import asyncio
import json
import os
import sys
import time

import aiohttp
from aiohttp import web

LISTEN, BACKEND, CTL = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
BASE = f"http://127.0.0.1:{BACKEND}"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "host", "content-length"}
st = {"inflight": 0, "held": 0, "hold": False, "hold_max_s": 900.0, "backend_up": False, "served": 0, "errors": 0,
      "since": time.time(), "gen_inflight": 0, "rejected": 0, "max_inflight": 0}
LIMIT = CTL.replace(".ctl.json", ".limit.json")
GEN = ("/v1/completions", "/v1/chat/completions", "/v1/responses", "/v1/messages")
gate = asyncio.Event()
session: aiohttp.ClientSession | None = None


async def ctl_loop():
    key = None
    while True:
        try:
            s = os.stat(CTL)
            k = (s.st_mtime_ns, s.st_size)
            if k != key:
                key = k
                d = json.load(open(CTL))
                st["hold"] = bool(d.get("hold", False))
                st["hold_max_s"] = float(d.get("hold_max_s", 900))
        except (OSError, ValueError):
            pass
        try:
            st["max_inflight"] = int(json.load(open(LIMIT)).get("max_inflight", 0) or 0)
        except (OSError, ValueError):
            st["max_inflight"] = 0
        try:
            async with session.get(BASE + "/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                st["backend_up"] = r.status == 200
        except Exception:   # noqa: BLE001
            st["backend_up"] = False
        if st["backend_up"] and not st["hold"]:
            gate.set()
        else:
            gate.clear()
        await asyncio.sleep(0.5)


async def handle(req: web.Request):
    if req.path == "/hpx/status":
        if req.remote not in ("127.0.0.1", "::1"):
            raise web.HTTPForbidden()
        return web.json_response(st)
    gen = req.path in GEN
    if gen and st["max_inflight"] and st["gen_inflight"] >= st["max_inflight"]:
        st["rejected"] += 1
        return web.json_response({"error": {"message": f"server at capacity ({st['max_inflight']} requests running + queued),"
                                            " retry later", "type": "rate_limit", "code": 429}}, status=429,
                                 headers={"Retry-After": "2"})
    if gen:
        st["gen_inflight"] += 1
    try:
        return await _handle(req)
    finally:
        if gen:
            st["gen_inflight"] -= 1


async def _handle(req: web.Request):
    body = await req.read()
    t0 = time.monotonic()
    if not gate.is_set():
        st["held"] += 1
        try:
            await asyncio.wait_for(gate.wait(), timeout=st["hold_max_s"])
        except asyncio.TimeoutError:
            st["errors"] += 1
            return web.json_response({"error": "backend restarting, retry later"}, status=503)
        finally:
            st["held"] -= 1
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    st["inflight"] += 1
    try:
        for attempt in range(3):   # a connect error right after a restart: wait for the gate again
            try:
                up = await session.request(req.method, BASE + req.path_qs, data=body, headers=headers,
                                           timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
                break
            except aiohttp.ClientConnectorError:
                gate.clear()
                try:
                    await asyncio.wait_for(gate.wait(), timeout=max(1.0, st["hold_max_s"] - (time.monotonic() - t0)))
                except asyncio.TimeoutError:
                    st["errors"] += 1
                    return web.json_response({"error": "backend unavailable"}, status=503)
        else:
            st["errors"] += 1
            return web.json_response({"error": "backend unavailable"}, status=503)
        async with up:
            resp = web.StreamResponse(status=up.status,
                                      headers={k: v for k, v in up.headers.items() if k.lower() not in HOP})
            await resp.prepare(req)
            try:
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
            except (ConnectionResetError, aiohttp.ClientError, asyncio.CancelledError):
                # client went away: close the backend side too, so vLLM aborts the request
                up.close()
                raise
            st["served"] += 1
            return resp
    finally:
        st["inflight"] -= 1


async def main():
    global session
    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=False), auto_decompress=False)
    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", LISTEN, backlog=4096).start()
    print(f"hpx :{LISTEN} -> :{BACKEND} ctl {CTL}", flush=True)
    await ctl_loop()


if __name__ == "__main__":
    asyncio.run(main())
