"""/api routes. Handlers are plain functions, so slow work runs in worker threads."""
import os
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import registry, samples
from .catalog import catalog
from .documents import MAX_BYTES, Blocked, Conflict, Missing, png, store
from .export import export, provenance

router = APIRouter(prefix="/api")


class StyleIn(BaseModel):
    font_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    size: float = Field(ge=2, le=3000)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    letter_spacing: float = Field(0, ge=-200, le=500)
    line_height: float = Field(0, ge=0, le=6000)
    baseline: float = Field(0, ge=-6000, le=12000)
    align: Literal["left", "center", "right", "justify"] = "left"
    stretch: float = Field(1, ge=.3, le=3)
    wrap: bool = False
    fit: Literal["none", "shrink"] = "none"
    texture: bool = True
    reuse: bool = True


Point = tuple[float, float]


class EditIn(BaseModel):
    region_id: str = Field(max_length=40)
    text: str = Field(max_length=5000)
    quad: tuple[Point, Point, Point, Point] | None = None
    style: StyleIn | None = None

    def args(self):
        return (self.region_id, self.text, self.quad,
                self.style.model_dump() if self.style else None)


class ExportIn(BaseModel):
    format: Literal["png", "jpeg", "pdf"]
    page: int = Field(0, ge=0)
    quality: int = Field(95, ge=30, le=100)
    label: bool = True


def install(app):
    """Attach the routes and turn domain errors into JSON answers."""
    codes = {Missing: 404, Conflict: 409, Blocked: 403, ValueError: 422}
    for kind, code in codes.items():
        app.add_exception_handler(kind, lambda _, exc, code=code: JSONResponse(
            {"detail": str(exc)}, status_code=code))
    app.include_router(router)


@router.get("/health")
def health():
    return dict(ok=True, engines=registry.names(), fonts=len(catalog.ensure().fonts))


@router.get("/samples")
def list_samples():
    return [dict(id=k, title=title) for k, (title, _) in samples.SAMPLES.items()]


@router.post("/samples/{name}")
def open_sample(name: str):
    if name not in samples.SAMPLES:
        raise Missing("Sample not found.")
    return store.create(png(samples.make(name).image), samples.SAMPLES[name][0] + ".png").public()


@router.get("/documents")
def list_documents():
    return store.list()


@router.post("/documents")
def upload(request: Request, file: UploadFile = File()):
    data = file.file.read(MAX_BYTES + 1)
    return store.create(data, file.filename).public()


@router.get("/documents/{doc_id}")
def get_document(doc_id: str):
    return store.get(doc_id).public()


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    store.delete(doc_id)
    return dict(ok=True)


@router.get("/documents/{doc_id}/pages/{n}/image")
def page_image(doc_id: str, n: int, original: bool = False):
    doc = store.get(doc_id)
    return Response(png(doc.original(n) if original else doc.current(n)), media_type="image/png")


@router.post("/documents/{doc_id}/pages/{n}/detect")
def detect(doc_id: str, n: int, later: BackgroundTasks, force: bool = False):
    doc = store.get(doc_id)
    regions = doc.regions(n, force)
    # On a low-memory cloud instance, defer full-page font measurement until needed.
    if (os.environ.get("GLYPHEDIT_HOSTED") != "1" and regions
            and regions[0]["mode"] == "image" and not doc.meta["blocked"]):
        later.add_task(doc.prepare, n)
    return dict(regions=regions, doc=doc.public())


@router.get("/documents/{doc_id}/pages/{n}/regions/{rid}/typography")
def typography(doc_id: str, n: int, rid: str):
    return store.get(doc_id).typography(n, rid)


@router.post("/documents/{doc_id}/pages/{n}/preview")
def preview(doc_id: str, n: int, edit: EditIn):
    done = store.get(doc_id).preview(n, *edit.args())
    if done is None:
        return Response(status_code=204)
    h, w = done.pixels.shape[:2]
    return Response(png(done.pixels), media_type="image/png", headers={
        "X-Patch-Box": f"{done.x},{done.y},{w},{h}", "X-Overflow": str(int(done.overflow)),
        "X-Reused": f"{done.reused:.3f}"})


@router.post("/documents/{doc_id}/pages/{n}/edits")
def commit(doc_id: str, n: int, edit: EditIn):
    doc = store.get(doc_id)
    doc.edit(n, *edit.args())
    return doc.public()


@router.delete("/documents/{doc_id}/pages/{n}/edits/{rid}")
def restore(doc_id: str, n: int, rid: str):
    doc = store.get(doc_id)
    doc.restore(n, rid)
    return doc.public()


@router.post("/documents/{doc_id}/undo")
def undo(doc_id: str):
    doc = store.get(doc_id)
    doc.move(-1)
    return doc.public()


@router.post("/documents/{doc_id}/redo")
def redo(doc_id: str):
    doc = store.get(doc_id)
    doc.move(1)
    return doc.public()


@router.post("/documents/{doc_id}/export")
def export_document(doc_id: str, request: ExportIn):
    doc = store.get(doc_id)
    doc.page(request.page)
    data, media, name = export(doc, request.format, request.page, request.quality, request.label)
    return Response(data, media_type=media, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


@router.get("/documents/{doc_id}/provenance")
def get_provenance(doc_id: str):
    return provenance(store.get(doc_id))


@router.get("/fonts")
def fonts():
    return [f.public() for f in catalog.ensure().fonts]


@router.get("/fonts/{font_id}/file")
def font_file(font_id: str):
    if font_id not in catalog.ensure().by_id:
        raise HTTPException(404, "Font not found.")
    path = catalog.browser_file(catalog.get(font_id))
    return FileResponse(path, media_type="font/otf" if path.suffix.lower() == ".otf" else "font/ttf",
                        headers={"Cache-Control": "private, max-age=86400"})
