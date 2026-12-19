"""FastAPI application for the QsimFR researcher studio.

Routes
------
``GET  /``                     the single-page workbench (static, no external assets)
``GET  /api/info``             version, registered devices and limits
``GET  /api/gates``            the composer's gate palette
``GET  /api/topology``         an emulated device graph with its calibration
``POST /api/simulate``         run a circuit on an ideal, noisy or emulated-QPU target
``POST /api/qasm/export``      circuit -> OpenQASM 3
``POST /api/qasm/import``      OpenQASM 3 -> circuit
``POST /api/export/python``    circuit -> runnable Python
``POST /api/diagnostics``      barren-plateau scan, expressibility, entangling capability
``POST /api/pipeline``         train a hybrid classical-quantum classifier

The studio also exposes the open QPU job protocol under ``/qpu/v1`` (the same
JSON protocol as :class:`~qsimfr.runtime.RESTTransport`), backed by an
emulated device, so ``get_device("qpu.openqasm", url=".../qpu")`` can target it.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from . import service

STATIC_DIR = Path(__file__).with_name("static")

__all__ = ["create_app", "main", "STATIC_DIR"]


def create_app(*, qpu_topology: str = "heavy_hex", qpu_qubits: int | None = None, qpu_rows: int = 1,
               qpu_cols: int = 2, qpu_quality: float = 1.0, qpu_token: str | None = None, seed: int = 7):
    """Build the FastAPI application (imports FastAPI lazily).

    Annotations in this module are evaluated eagerly on purpose: the route signatures
    refer to ``Request``, which is only imported here, inside the factory.
    """
    from fastapi import Body, FastAPI, Header, Query, Request
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    from ..runtime.emulator import DeviceCalibration, MockQPUBackend, NoisyHardwareEmulator
    from ..runtime.qpu import _job_doc

    app = FastAPI(title="QsimFR Studio", version=service.info()["version"], docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")

    cal = DeviceCalibration.synthetic(qpu_topology, qpu_qubits, rows=qpu_rows, cols=qpu_cols, quality=qpu_quality,
                                      seed=seed)
    backend = MockQPUBackend(NoisyHardwareEmulator(cal, seed=seed), seed=seed)
    app.state.qpu_backend = backend

    @app.exception_handler(service.StudioError)
    async def _studio_error(_: Request, exc: service.StudioError):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    # ---- static UI -------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ---- studio API --------------------------------------------------------------------
    @app.get("/api/info")
    def api_info() -> dict:
        return service.info()

    @app.get("/api/gates")
    def api_gates() -> list[dict]:
        return service.gate_palette()

    @app.get("/api/topology")
    def api_topology(name: str = Query("linear"), device_qubits: int | None = Query(None), rows: int | None = None,
                     cols: int | None = None, quality: float = 1.0, seed: int = 7) -> dict:
        return service.topology({"topology": name, "device_qubits": device_qubits, "rows": rows, "cols": cols,
                                 "quality": quality, "seed": seed})

    @app.post("/api/simulate")
    def api_simulate(payload: dict[str, Any] = Body(...)) -> dict:
        return service.simulate(payload)

    @app.post("/api/qasm/export")
    def api_qasm_export(payload: dict[str, Any] = Body(...)) -> dict:
        return service.export_qasm(payload)

    @app.post("/api/qasm/import")
    def api_qasm_import(payload: dict[str, Any] = Body(...)) -> dict:
        return service.import_qasm(payload)

    @app.post("/api/export/python")
    def api_export_python(payload: dict[str, Any] = Body(...)) -> dict:
        return service.export_python(payload)

    @app.post("/api/diagnostics")
    def api_diagnostics(payload: dict[str, Any] = Body(...)) -> dict:
        return service.diagnostics(payload)

    @app.post("/api/pipeline")
    def api_pipeline(payload: dict[str, Any] = Body(...)) -> dict:
        return service.pipeline(payload)

    # ---- open QPU job protocol --------------------------------------------------------
    def _auth(authorization: str | None):
        if qpu_token and authorization != f"Bearer {qpu_token}":
            return JSONResponse(status_code=401, content={"error": "unauthorized"})
        return None

    @app.get("/qpu/v1/target")
    def qpu_target(authorization: str | None = Header(None)):
        return _auth(authorization) or backend.describe()

    @app.post("/qpu/v1/jobs", status_code=201)
    async def qpu_submit(request: Request, authorization: str | None = Header(None)):
        denied = _auth(authorization)
        if denied:
            return denied
        try:
            doc = json.loads((await request.body()).decode() or "{}")
            if doc.get("format", "openqasm3") != "openqasm3":
                return JSONResponse(status_code=400, content={"error": "only openqasm3 programs are accepted"})
            shots = int(doc.get("shots", 1024))
            if not 1 <= shots <= service.MAX_SHOTS:
                raise ValueError("shots out of range")
            jid = backend.submit(str(doc["program"]), shots)
        except (ValueError, KeyError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return {"id": jid}

    @app.get("/qpu/v1/jobs/{job_id}")
    def qpu_job(job_id: str, authorization: str | None = Header(None)):
        denied = _auth(authorization)
        if denied:
            return denied
        try:
            return _job_doc(backend, job_id)
        except KeyError:
            return JSONResponse(status_code=404, content={"error": f"unknown job {job_id}"})

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qsimfr-studio", description="QsimFR researcher studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--qpu-topology", default="heavy_hex",
                        choices=["linear", "ring", "grid", "heavy_hex", "full"])
    parser.add_argument("--qpu-qubits", type=int, default=None)
    parser.add_argument("--qpu-quality", type=float, default=1.0)
    parser.add_argument("--qpu-token", default=None, help="require this bearer token on /qpu/v1")
    args = parser.parse_args(argv)
    import uvicorn

    app = create_app(qpu_topology=args.qpu_topology, qpu_qubits=args.qpu_qubits, qpu_quality=args.qpu_quality,
                     qpu_token=args.qpu_token)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":  # pragma: no cover
    main()
