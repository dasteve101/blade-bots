"""Local web server for the game. Fights run in the browser; this only hands out
files and converts checkpoints, so new generations appear while training runs."""
import argparse

from aiohttp import web

from . import winrates
from .export import ROOT, RUNS, brain_bytes, model_json, state


async def brain(req):
    run, name, side = (req.match_info[k] for k in ("run", "name", "side"))
    f = RUNS / run / f"{name}.pt"
    if not f.exists():
        raise web.HTTPNotFound(text="no such checkpoint")
    return web.Response(body=brain_bytes(f, side == "blue"), content_type="application/octet-stream")


@web.middleware
async def no_cache(req, handler):
    r = await handler(req)
    r.headers["Cache-Control"] = "no-cache"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--port", type=int, default=8666)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    app = web.Application(middlewares=[no_cache])

    async def model(_):
        return web.Response(text=model_json(), content_type="application/json")

    async def st(_):
        return web.json_response(state(a.run))

    async def rates(_):                                       # as far as they have got, where the public site waits for all
        done = winrates.read()
        gens = [g for g in winrates.generations() if any(g in (a[0], b[0]) for a, b in done)]
        return web.json_response(winrates.table(done, winrates.fighters(gens)))

    async def index(_):
        return web.FileResponse(ROOT / "web" / "index.html")

    app.router.add_get("/", index)
    app.router.add_get("/data/model.json", model)
    app.router.add_get("/data/state.json", st)
    app.router.add_get("/data/winrates.json", rates)
    app.router.add_get(r"/data/brains/{run:[\w-]+}/{name:[\w-]+}.{side:red|blue}.bin", brain)
    app.router.add_static("/", ROOT / "web")
    print(f"open http://{a.host}:{a.port}", flush=True)
    web.run_app(app, host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
