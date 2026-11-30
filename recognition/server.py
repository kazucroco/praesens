"""Praesens recognition service.

A separate FastAPI app from the main API (api/praesens_api.py). It owns the
webcam, keeps the FAISS gallery in memory, loads guests from the main API on
startup, and pushes "guest detected" events to the dashboard over a WebSocket.

Run from the repo root, after the main API is up on port 8000:

    fastapi run recognition/server.py --port 8001

Settings come from PRAESENS_* environment variables (see praesens_face/config.py).
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware

from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from praesens_face import EnrollmentError, FaceEngine, GuestEvent, build_router
from praesens_face.api_sync import ApiClient
from praesens_face.router import check_token

security = HTTPBearer()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("praesens_face.server")

engine = FaceEngine()
api = ApiClient(engine.settings.api_url, engine.settings.photo_root)

def _test_auth_headers(credentials: HTTPAuthorizationCredentials = Depends(security)):
    check_token(engine.settings.api_url, credentials.credentials)


# Activity log: each confirmed arrival is written to the main API's log.
# Listeners run on the camera thread, so the HTTP call goes to a worker thread
# to keep frames flowing while the main API is slow or down.
_log_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="activity-log")


def log_arrival(event: GuestEvent) -> None:
    """Engine listener: queue a log entry for a confirmed match. "review"
    (possible match) events only show a popup, so a lookalike never ends up
    in the log, which can't be edited."""
    if event.status == "match":
        _log_pool.submit(_submit_log, event.guest_id)


def _submit_log(guest_id: str) -> None:
    try:
        api.submit_log(guest_id)
    except (OSError, ValueError) as e:  # requests errors are OSErrors
        log.warning("could not add guest %s to the activity log: %s", guest_id, e)


engine.add_listener(log_arrival)


def sync_all() -> dict:
    """Rebuild the gallery from every user in the main API."""
    guests, errors = api.guests_with_photos()
    errors.update(engine.rebuild(guests))
    for gid, err in errors.items():
        log.warning("guest %s not enrolled: %s", gid, err)
    return {"enrolled": len(engine.gallery.guests()), "skipped": errors}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await engine.startup()
    if engine.settings.sync_on_startup:
        try:
            result = await asyncio.to_thread(sync_all)
            log.info("loaded %d guests from %s", result["enrolled"], api.api_url)
        except OSError as e:  # API not running yet; POST /faces/sync later
            log.warning("could not reach the main API at %s: %s", api.api_url, e)
    yield
    await engine.shutdown()
    _log_pool.shutdown(wait=False)


app = FastAPI(title="Praesens recognition", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in engine.settings.cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(build_router(engine))


@app.post("/faces/sync")
def sync(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    """Reload every guest from the main API (e.g. after bulk changes)."""
    _test_auth_headers(credentials)

    try:
        return sync_all()
    except OSError as e:
        raise HTTPException(502, f"main API not reachable: {e}")


@app.post("/faces/guests/{guest_id}/sync")
def sync_one(
    guest_id: str,
    credentials: HTTPAuthorizationCredentials = Depends(security)
    ) -> dict:
    """Re-enroll one guest from their photo in the main API. The API (or the
    dashboard) calls this after creating a guest or changing their photo."""
    _test_auth_headers(credentials)

    try:
        n = engine.enroll(guest_id, api.iter_guest(guest_id))
    except EnrollmentError as e:
        raise HTTPException(422, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, f"guest {guest_id} has no readable photo: {e}")
    except OSError as e:
        raise HTTPException(502, f"could not load guest {guest_id} from the main API: {e}")
    return {"guest_id": guest_id, "vectors": n}
