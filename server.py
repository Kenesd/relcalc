"""
FastAPI backend for RelCalc - reliability calculator.
"""
import json
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from typing import List, Optional

from core import (
    Component, ReliabilityResult, BlockType, calculate,
    series_r, parallel_r, k_of_n_r, standby_r, component_r
)

app = FastAPI(title="RelCalc - Reliability Calculator", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ComponentIn(BaseModel):
    id: str
    name: str
    failure_rate: float
    repair_rate: float = 0.0


class CalcRequest(BaseModel):
    components: List[ComponentIn]
    block_type: str  # series, parallel, k_of_n, standby
    time: float = 10000.0
    time_min: float = 0.0
    time_max: float = 50000.0
    num_points: int = 200
    k: int = 2


@app.get("/")
async def root():
    return {
        "name": "RelCalc",
        "version": "0.1.0",
        "endpoints": ["/api/calc", "/api/examples", "/api/export"]
    }


@app.get("/api/examples")
async def examples():
    """Pre-built example configurations."""
    return {
        "series_3": {
            "name": "Series: 3 components",
            "components": [
                {"id": "c1", "name": "Sensor", "failure_rate": 1e-5, "repair_rate": 0},
                {"id": "c2", "name": "Controller", "failure_rate": 5e-6, "repair_rate": 0},
                {"id": "c3", "name": "Actuator", "failure_rate": 2e-5, "repair_rate": 0},
            ],
            "block_type": "series",
            "time": 10000,
            "time_min": 0,
            "time_max": 100000,
            "k": 2,
        },
        "parallel_2": {
            "name": "Parallel: 2 redundant sensors",
            "components": [
                {"id": "c1", "name": "Sensor A", "failure_rate": 1e-5, "repair_rate": 0},
                {"id": "c2", "name": "Sensor B", "failure_rate": 1e-5, "repair_rate": 0},
            ],
            "block_type": "parallel",
            "time": 10000,
            "time_min": 0,
            "time_max": 200000,
            "k": 2,
        },
        "2oo3": {
            "name": "2-out-of-3 voting",
            "components": [
                {"id": "c1", "name": "Channel 1", "failure_rate": 1e-5, "repair_rate": 0},
                {"id": "c2", "name": "Channel 2", "failure_rate": 1e-5, "repair_rate": 0},
                {"id": "c3", "name": "Channel 3", "failure_rate": 1e-5, "repair_rate": 0},
            ],
            "block_type": "k_of_n",
            "time": 10000,
            "time_min": 0,
            "time_max": 200000,
            "k": 2,
        },
        "standby_2": {
            "name": "Standby: 1 active + 1 backup",
            "components": [
                {"id": "c1", "name": "Primary", "failure_rate": 1e-5, "repair_rate": 0},
                {"id": "c2", "name": "Backup", "failure_rate": 1e-5, "repair_rate": 0},
            ],
            "block_type": "standby",
            "time": 10000,
            "time_min": 0,
            "time_max": 300000,
            "k": 2,
        },
    }


@app.post("/api/calc")
async def calc(req: CalcRequest):
    """Calculate reliability metrics."""
    try:
        components = [
            Component(
                id=c.id, name=c.name,
                failure_rate=c.failure_rate,
                repair_rate=c.repair_rate
            )
            for c in req.components
        ]

        bt = BlockType(req.block_type)
        result = calculate(
            components=components,
            block_type=bt,
            time=req.time,
            time_range=(req.time_min, req.time_max),
            num_points=req.num_points,
            k=req.k,
        )

        return {
            "r_at_time": result.r_at_time,
            "mtbf": result.mtbf,
            "failure_rate": result.failure_rate,
            "availability": result.availability,
            "time_points": result.time_points.tolist(),
            "r_curve": result.r_curve.tolist(),
            "pdf_curve": result.pdf_curve.tolist(),
            "time": req.time,
            "block_type": req.block_type,
            "num_components": len(components),
            "k": req.k,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/export")
async def export_report(req: CalcRequest):
    """Export results as JSON (PDF export can be added later)."""
    try:
        components = [
            Component(id=c.id, name=c.name, failure_rate=c.failure_rate, repair_rate=c.repair_rate)
            for c in req.components
        ]
        bt = BlockType(req.block_type)
        result = calculate(
            components=components, block_type=bt, time=req.time,
            time_range=(req.time_min, req.time_max),
            num_points=req.num_points, k=req.k,
        )

        report = {
            "system": {
                "block_type": req.block_type,
                "num_components": len(components),
                "k": req.k,
                "time_evaluated": req.time,
            },
            "components": [
                {"id": c.id, "name": c.name, "failure_rate": c.failure_rate, "repair_rate": c.repair_rate}
                for c in components
            ],
            "results": {
                "R(t)": result.r_at_time,
                "MTBF_hours": result.mtbf,
                "failure_rate_per_hour": result.failure_rate,
                "availability": result.availability,
            },
        }
        return Response(
            content=json.dumps(report, indent=2, ensure_ascii=False),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=relcalc_report.json"}
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))