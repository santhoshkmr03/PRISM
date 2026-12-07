"""FastAPI REST Service for Handwriting-Based Dyslexia & Dysgraphia Screening.

⚠️ SCREENING TOOL ONLY: This API provides an automated experimental screening
assessment, NOT a diagnostic instrument. It provides risk estimations based on
handwriting patterns and must NEVER replace formal clinical evaluation
by qualified educational psychologists or medical specialists.
"""

import base64
import io
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict
from unicodedata import category as unicode_category
from urllib.parse import quote, urlsplit
import uuid

# Add project root to sys.path when invoked as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from src.auth import require_user
from src.report_generator import generate_screening_pdf
from src.screening_engine import DISCLAIMER_TEXT, DyslexiaScreeningEngine

logger = logging.getLogger("prism.api")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MiB (matches frontend limit)
MAX_IMAGE_PIXELS = 40_000_000        # Guard against decompression bombs
ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
ALLOWED_INPUT_MODES = {"page"}

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

app = FastAPI(
    title="Dyslexia Handwriting Screening REST API",
    description=(
        "Standardized REST API for handwriting-based neuromotor risk screening for "
        "dyslexia and dysgraphia. Built on 5-fold cross-validated deep ensembles "
        "(ConvNeXt-Tiny & ResNet-50 + Attention Multiple Instance Learning).\n\n"
        f"**CLINICAL NOTICE:** {DISCLAIMER_TEXT}"
    ),
    version="1.0.0",
)


def _build_allowed_origins() -> list[str]:
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]
    if extra_origin := os.environ.get("FRONTEND_URL", "").strip():
        parsed = urlsplit(extra_origin.rstrip("/"))
        if parsed.scheme in {"http", "https"} and parsed.netloc and not parsed.path:
            origins.append(f"{parsed.scheme}://{parsed.netloc}")
        else:
            logger.warning("Ignoring invalid FRONTEND_URL origin.")
    return origins


_allow_all = os.environ.get("ALLOW_ALL_ORIGINS", "").strip().lower() in {"1", "true", "yes"}
_origin_regex = os.environ.get("CORS_ORIGIN_REGEX", r"https://.*\.vercel\.app")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allow_all else _build_allowed_origins(),
    allow_origin_regex=None if _allow_all else _origin_regex,
    allow_credentials=not _allow_all,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Engine Cache (lazy singleton)
_ENGINES: Dict[str, DyslexiaScreeningEngine] = {}


def get_engine_instance(backbone: str = "convnext_tiny") -> DyslexiaScreeningEngine:
    """Retrieve or initialize the singleton screening engine for the specified backbone."""
    backbone = (backbone or "").lower()
    if backbone not in ("convnext_tiny", "resnet50"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported backbone: '{backbone}'. Must be 'convnext_tiny' or 'resnet50'.",
        )
    if backbone not in _ENGINES:
        try:
            _ENGINES[backbone] = DyslexiaScreeningEngine(backbone=backbone)
        except RuntimeError as exc:
            logger.error("Failed to initialize screening engine (%s): %s", backbone, exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Screening models are unavailable on the server.",
            ) from exc
    return _ENGINES[backbone]


async def _read_validated_image(file: UploadFile) -> Image.Image:
    """Read, size-check, and decode an uploaded PNG/JPEG/WebP/BMP image safely."""
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded image exceeds the 25 MiB size limit.",
        )

    try:
        with Image.open(io.BytesIO(contents)) as opened:
            if opened.format and opened.format.upper() not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Unsupported image format. Upload a PNG, JPEG, WebP, or BMP image.",
                )
            opened.load()
            return opened.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        logger.warning("Rejected invalid image upload: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        ) from exc


def _validate_input_mode(input_mode: str) -> None:
    if (input_mode or "").lower() not in ALLOWED_INPUT_MODES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported input_mode. Only 'page' is supported.",
        )


def _encode_png_data_url(image_obj: Any) -> str | None:
    if isinstance(image_obj, Image.Image):
        pil_img = image_obj
    elif hasattr(image_obj, "__array__"):
        pil_img = Image.fromarray(np.asarray(image_obj, dtype=np.uint8))
    else:
        return None
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def _run_page_prediction(engine: DyslexiaScreeningEngine, pil_img: Image.Image) -> Dict[str, Any]:
    try:
        return engine.predict_page(pil_img)
    except RuntimeError as exc:
        logger.error("Screening engine runtime failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Screening models are unavailable on the server.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected inference failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Screening inference failed.",
        ) from exc


@app.get("/", tags=["General"])
def root_info() -> Dict[str, Any]:
    """Root info endpoint providing service metadata and disclaimer."""
    return {
        "service": "Dyslexia Handwriting Screening REST API",
        "version": "1.0.0",
        "status": "online",
        "documentation": "/docs",
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/health", tags=["General"])
def health_check() -> Dict[str, Any]:
    """Health check endpoint reporting GPU/CPU compute capability and available models."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU (Host)"
    return {
        "status": "healthy",
        "compute_device": device_name,
        "cuda_available": cuda_available,
        "supported_backbones": ["convnext_tiny", "resnet50"],
        "screening_disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/api/v1/screen", tags=["Screening"], dependencies=[Depends(require_user)])
async def screen_handwriting(
    file: UploadFile = File(..., description="Handwriting image file (PNG, JPG, JPEG, WebP, BMP)"),
    backbone: str = Query("convnext_tiny", description="Neural backbone ('convnext_tiny' or 'resnet50')"),
    input_mode: str = Query("page", description="Analysis mode: 'page' (Full-page / sentence handwriting specimen)"),
    include_overlay_base64: bool = Query(True, description="Whether to include the attention heatmap base64 data"),
) -> Dict[str, Any]:
    """Screen an uploaded handwriting image for dyslexia/dysgraphia neuromotor signals."""
    _validate_input_mode(input_mode)
    pil_img = await _read_validated_image(file)
    engine = get_engine_instance(backbone=backbone)
    raw_res = _run_page_prediction(engine, pil_img)

    response_data: Dict[str, Any] = {
        "disclaimer": raw_res["disclaimer"],
        "input_type": raw_res["input_type"],
        "backbone": raw_res.get("backbone", backbone),
        "risk_score": round(float(raw_res["risk_score"]), 4),
        "risk_percentage": round(float(raw_res["risk_percentage"]), 2),
        "risk_category": raw_res["risk_category"],
        "screening_classification": raw_res["screening_classification"],
        "uncertainty_band": raw_res["uncertainty_band"],
        "per_fold_predictions": raw_res["per_fold_predictions"],
        "models_in_ensemble": raw_res["models_in_ensemble"],
        "ink_mass_fraction": raw_res.get("ink_mass_fraction"),
    }

    if include_overlay_base64 and (attn_url := _encode_png_data_url(raw_res.get("attention_overlay"))):
        response_data["attention_overlay_base64"] = attn_url

    if ig_url := _encode_png_data_url(raw_res.get("full_page_ig_overlay")):
        response_data["ig_overlay_base64"] = ig_url

    if cam_url := _encode_png_data_url(raw_res.get("gradcam_overlay")):
        response_data["gradcam_overlay_base64"] = cam_url
        if raw_res.get("gradcam_target") == "ensemble_mean":
            response_data["gradcam_target"] = "ensemble_mean"

    if orig_url := _encode_png_data_url(pil_img):
        response_data["original_image_base64"] = orig_url

    return response_data


@app.post("/predict", tags=["Legacy Frontend"], dependencies=[Depends(require_user)])
async def predict_compatibility(
    file: UploadFile = File(..., description="Handwriting image file (PNG, JPG, JPEG, WebP, BMP)"),
) -> Dict[str, Any]:
    """Compatibility endpoint for the legacy frontend (runs 5-fold ConvNeXt-Tiny ensemble + IG & GradCAM)."""
    pil_img = await _read_validated_image(file)
    engine = get_engine_instance(backbone="convnext_tiny")
    raw_res = _run_page_prediction(engine, pil_img)

    risk_score = float(raw_res["risk_score"])
    is_at_risk = risk_score >= 0.50

    ig_b64 = _encode_png_data_url(raw_res.get("full_page_ig_overlay"))
    gradcam_b64 = _encode_png_data_url(raw_res.get("gradcam_overlay"))
    attention_b64 = _encode_png_data_url(raw_res.get("attention_overlay"))

    spec_id = f"NW-{uuid.uuid4().hex[:6].upper()}"
    category = "Reversal" if is_at_risk else "Normal"
    conf = round(risk_score * 100, 1) if is_at_risk else round((1.0 - risk_score) * 100, 1)

    return {
        "id": spec_id,
        "category": category,
        "class_name": category,
        "confidence": conf,
        "probabilities": {
            "Normal": round((1.0 - risk_score) * 100, 1),
            "Reversal": round(risk_score * 100, 1),
            "Corrected": round(min(risk_score, 1.0 - risk_score) * 20, 1),
        },
        "risk_score": risk_score,
        "risk_percentage": round(risk_score * 100, 1),
        "screening_classification": raw_res.get(
            "screening_classification",
            "Elevated Risk Pattern" if is_at_risk else "Typical Handwriting Pattern",
        ),
        "uncertainty_band": raw_res.get("uncertainty_band"),
        "ig_overlay_base64": ig_b64,
        "gradcam_overlay_base64": gradcam_b64 or attention_b64,
        "attention_overlay_base64": attention_b64,
        "filename": file.filename or "specimen.png",
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/api/v1/report", tags=["Screening"], dependencies=[Depends(require_user)])
async def generate_screening_report(
    file: UploadFile = File(..., description="Handwriting image file (PNG, JPG, JPEG, WebP, BMP)"),
    student_id: str = Form("Anonymous Student", description="Student identifier for report"),
    examiner_name: str = Form("Clinical Specialist", description="Examiner or institution name"),
    backbone: str = Form("convnext_tiny", description="Neural backbone ('convnext_tiny' or 'resnet50')"),
    input_mode: str = Form("page", description="Analysis mode: 'page' (Full-page / sentence handwriting specimen)"),
) -> Response:
    """Screen an image and return a downloadable experimental screening summary."""
    _validate_input_mode(input_mode)
    pil_img = await _read_validated_image(file)
    engine = get_engine_instance(backbone=backbone)
    raw_res = _run_page_prediction(engine, pil_img)

    try:
        pdf_bytes = generate_screening_pdf(
            result=raw_res,
            original_image=pil_img,
            student_id=student_id[:120],
            examiner_name=examiner_name[:120],
        )
    except Exception as exc:
        logger.exception("PDF report generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="PDF report generation failed.",
        ) from exc

    safe_id = "".join(
        char if char.isalnum() or unicode_category(char).startswith("M") or char in "._-" else "_"
        for char in student_id
    ).strip("._-")[:60]
    filename = f"PRISM-{safe_id or 'Screening'}.pdf"
    disposition = f"attachment; filename=\"PRISM-Screening.pdf\"; filename*=UTF-8''{quote(filename, safe='')}"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


@app.post("/api/v1/screen-letters-ig", tags=["Screening"], dependencies=[Depends(require_user)])
async def screen_fullpage_letters_ig(
    file: UploadFile = File(..., description="Full-page handwriting image (PNG, JPG, JPEG, WebP, BMP)"),
    max_crops: int = Query(60, ge=1, le=200, description="Maximum character crops to segment and analyze"),
    include_images_base64: bool = Query(True, description="Whether to include full-page IG and box overlays as base64"),
) -> Dict[str, Any]:
    """Segment individual character strokes using OpenCV contours and compute PageModel IG stroke overlays."""
    pil_img = await _read_validated_image(file)
    engine = get_engine_instance(backbone="convnext_tiny")

    try:
        raw_res = engine.segment_and_screen_letters_ig(pil_img, max_crops=max_crops)
    except RuntimeError as exc:
        logger.error("Letter-level IG runtime failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Screening models are unavailable on the server.",
        ) from exc
    except Exception as exc:
        logger.exception("Letter-level IG pipeline failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stroke-level attribution failed.",
        ) from exc

    crops_summary = [
        {
            "index": c["index"],
            "box": c["box"],
            "risk_probability": c["risk_probability"],
            "is_elevated": c["is_elevated"],
        }
        for c in raw_res["crop_results"]
    ]

    response_data: Dict[str, Any] = {
        "disclaimer": raw_res["disclaimer"],
        "total_letters_detected": raw_res["total_letters_detected"],
        "elevated_letters_count": raw_res["elevated_letters_count"],
        "elevated_letters_percentage": raw_res["elevated_letters_percentage"],
        "mean_letter_risk": raw_res["mean_letter_risk"],
        "crops": crops_summary,
    }

    if include_images_base64:
        if ig_url := _encode_png_data_url(raw_res.get("full_page_ig_overlay")):
            response_data["full_page_ig_overlay_base64"] = ig_url
        if box_url := _encode_png_data_url(raw_res.get("annotated_boxes_image")):
            response_data["annotated_boxes_base64"] = box_url

    return response_data


# Mount compiled legacy JS frontend if dist exists
frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/ui", StaticFiles(directory=str(frontend_dist), html=True), name="ui")
