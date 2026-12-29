"""/api routes. Handlers are plain functions, so slow work runs in worker threads."""
import errno
import os
from typing import Literal
from urllib.parse import quote

import numpy as np
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from objects import assets

from . import registry, review, samples
from .catalog import catalog
from .documents import MAX_BYTES, Blocked, Conflict, Missing, NeedsPassword, png, store
from .export import export, final, provenance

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
    mixed: bool = True


Point = tuple[float, float]


class EditIn(BaseModel):
    region_id: str = Field(max_length=40)
    text: str = Field(max_length=5000)
    quad: tuple[Point, Point, Point, Point] | None = None
    style: StyleIn | None = None
    stand_in: bool = False                     # Set missing letters in the suggested full font

    def args(self):
        return (self.region_id, self.text, self.quad,
                self.style.model_dump() if self.style else None, self.stand_in)


Quad = tuple[Point, Point, Point, Point]


class ObjectIn(BaseModel):
    """Changes to one picture or drawing. Fields left out stay as they are."""
    quad: Quad | None = None
    crop: tuple[float, float, float, float] | None = None
    fit: Literal["contain", "cover", "stretch", "original", "custom"] | None = None
    flip_h: bool | None = None
    flip_v: bool | None = None
    opacity: float | None = Field(None, ge=0, le=1)
    blend: bool | None = None                  # Match a new picture to the scan it is put on
    hidden: bool | None = None
    asset: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")
    scope: Literal["one", "all"] = "one"


class NewObjectIn(BaseModel):
    kind: Literal["image", "drawing", "copy", "region"]
    quad: Quad | None = None
    asset: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")
    fit: Literal["contain", "cover", "stretch", "original"] = "contain"
    copy_of: tuple[int, str] | None = None
    points: list[Point] | None = Field(None, max_length=5000)
    color: str = Field("#111111", pattern=r"^#[0-9a-fA-F]{6}$")
    width: float = Field(3, ge=.2, le=500)
    opacity: float = Field(1, ge=.05, le=1)
    blend: bool = True


class BatchItem(EditIn):
    page: int = Field(ge=0)


class BatchIn(BaseModel):
    edits: list[BatchItem] = Field(min_length=1, max_length=500)
    label: str | None = Field(None, max_length=80)


class TextIn(BaseModel):
    text: str = Field(max_length=5000)


class ExportIn(BaseModel):
    format: Literal["png", "jpeg", "pdf"]
    page: int = Field(0, ge=0)
    quality: int = Field(95, ge=30, le=100)
    label: bool = True
    searchable: bool = True


def after(later, work, *args):
    """Do something once the answer is sent. The browser version waits for a quiet moment instead."""
    later.add_task(work, *args)


def install(app):
    """Attach the routes and turn domain errors into JSON answers."""
    codes = {NeedsPassword: 401, Missing: 404, Conflict: 409, Blocked: 403, ValueError: 422,
             registry.Unavailable: 503}
    for kind, code in codes.items():
        app.add_exception_handler(kind, lambda _, exc, code=code: JSONResponse(
            {"detail": str(exc), **getattr(exc, "extra", {})}, status_code=code))

    @app.exception_handler(OSError)
    def disk(_, exc):
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            return JSONResponse({"detail": "The disk is full. Delete old documents, then try again."},
                                status_code=507)
        raise exc

    @app.exception_handler(MemoryError)
    def memory(_, exc):
        return JSONResponse({"detail": "This page needs more memory than is free. Your saved edits "
                                       "are safe; try a smaller scan."}, status_code=503)
    app.include_router(router)


@router.get("/health")
def health():
    """Answers at once, whatever else is going on. See /api/ready for whether editing works."""
    return dict(ok=True, engines=registry.names(), fonts=len(catalog.fonts or ()),
                hosted=os.environ.get("GLYPHEDIT_HOSTED") == "1")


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
def upload(request: Request, file: UploadFile = File(), password: str | None = Form(None)):
    data = file.file.read(MAX_BYTES + 1)
    return store.create(data, file.filename, password).public()


@router.get("/documents/{doc_id}")
def get_document(doc_id: str):
    return store.get(doc_id).public()


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    store.delete(doc_id)
    return dict(ok=True)


@router.get("/documents/{doc_id}/pages/{n}/image")
def page_image(doc_id: str, n: int, original: bool = False, without: str | None = None,
               width: int | None = Query(None, ge=32, le=2000), label: bool = False):
    """The page as edited. `without` leaves one picture out, for moving it on screen.
    `label` adds the visible note an export would add."""
    doc = store.get(doc_id)
    if width:                                  # A small picture for the list of pages
        return Response(doc.thumbnail(n, width), media_type="image/png")
    if label and not original:
        with doc.lock:
            return Response(png(np.asarray(final(doc, n, True))), media_type="image/png")
    return Response(png(doc.original(n) if original else doc.current(n, without)),
                    media_type="image/png")


# Pictures and drawings --------------------------------------------------------------------

def _changed(doc, n, oid=None):
    return dict(doc=doc.public(), id=oid,
                objects=[o.public() for o in doc.objects.count(doc.objects.list(n))])


def _picture(image):
    return Response(assets.png(image), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


def _file(data, name):
    kinds = dict(png="image/png", jpg="image/jpeg", webp="image/webp", heic="image/heic",
                 jp2="image/jp2", zip="application/zip")
    return Response(data, media_type=kinds.get(name.rsplit(".", 1)[-1], "application/octet-stream"),
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


@router.get("/documents/{doc_id}/pages/{n}/objects")
def list_objects(doc_id: str, n: int, every: bool = False):
    """Pictures and drawings on a page. `every` adds text, vector art, notes and the page."""
    doc = store.get(doc_id)
    doc.detect(n)                              # Listing needs the text; read it without holding on
    with doc.lock:
        found = doc.objects.count(doc.objects.list(n))
        return [o.public() for o in (doc.objects.others(n) + found if every else found)]


@router.post("/documents/{doc_id}/pages/{n}/objects")
def add_object(doc_id: str, n: int, new: NewObjectIn):
    doc = store.get(doc_id)
    with doc.lock:
        oid = doc.objects.add(n, new.kind, new.quad, new.asset, new.copy_of, new.points,
                              new.color, new.width, new.opacity, new.fit, new.blend)
        return _changed(doc, n, oid)


@router.put("/documents/{doc_id}/pages/{n}/objects/{oid}")
def edit_object(doc_id: str, n: int, oid: str, change: ObjectIn):
    doc = store.get(doc_id)
    with doc.lock:
        doc.objects.edit(n, oid, change.model_dump(exclude={"scope"}, exclude_none=True),
                         change.scope == "all")
        return _changed(doc, n, oid)


@router.delete("/documents/{doc_id}/pages/{n}/objects/{oid}")
def reset_object(doc_id: str, n: int, oid: str):
    """Take back all changes to one object. Added objects and marked areas go away."""
    doc = store.get(doc_id)
    with doc.lock:
        doc.objects.reset(n, oid)
        return _changed(doc, n)


@router.get("/documents/{doc_id}/pages/{n}/objects/{oid}/source")
def object_source(doc_id: str, n: int, oid: str, size: int = Query(1600, ge=16, le=6000)):
    doc = store.get(doc_id)
    with doc.lock:
        return _picture(doc.objects.picture(n, oid, size))


@router.get("/documents/{doc_id}/pages/{n}/objects/{oid}/extract")
def extract_object(doc_id: str, n: int, oid: str):
    doc = store.get(doc_id)
    with doc.lock:
        return _file(*doc.objects.extract(n, oid))


@router.get("/documents/{doc_id}/images")
def list_images(doc_id: str):
    """Every picture known so far. `pending` lists pages not yet searched for scanned ones."""
    doc = store.get(doc_id)
    with doc.lock:
        return dict(images=[o.public() for o in doc.objects.everywhere()],
                    pending=doc.objects.pending())


@router.get("/documents/{doc_id}/images.zip")
def zip_images(doc_id: str):
    doc = store.get(doc_id)
    with doc.lock:
        return _file(doc.objects.archive(), doc.meta["name"].rsplit(".", 1)[0] + "-images.zip")


@router.post("/documents/{doc_id}/assets")
def add_asset(doc_id: str, file: UploadFile = File()):
    """Store a replacement picture with the document, before it is used."""
    doc = store.get(doc_id)
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"Choose a picture under {MAX_BYTES // 1000000} MB.")
    return assets.save(doc.objects.assets, data, file.filename)


@router.get("/documents/{doc_id}/assets/{key}")
def show_asset(doc_id: str, key: str, size: int = Query(1600, ge=16, le=6000)):
    image = assets.picture(store.get(doc_id).objects.assets, key).copy()
    image.thumbnail((size, size))
    return _picture(image)


@router.post("/documents/{doc_id}/pages/{n}/detect")
def detect(doc_id: str, n: int, later: BackgroundTasks, force: bool = False):
    doc = store.get(doc_id)
    regions = doc.detect(n, force)
    # On a low-memory cloud instance, defer full-page font measurement until needed.
    if (os.environ.get("GLYPHEDIT_HOSTED") != "1" and regions
            and regions[0]["mode"] == "image" and not doc.meta["blocked"]):
        after(later, doc.prepare, n)
    return dict(regions=regions, doc=doc.public())


@router.get("/documents/{doc_id}/pages/{n}/regions/{rid}/typography")
def typography(doc_id: str, n: int, rid: str, later: BackgroundTasks):
    doc = store.get(doc_id)
    found = doc.typography(n, rid)
    after(later, doc.warm, n, rid)             # The style shows at once; the rest follows
    return found


@router.post("/documents/{doc_id}/pages/{n}/preview")
def preview(doc_id: str, n: int, edit: EditIn):
    done = store.get(doc_id).preview(n, *edit.args()[:4])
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


@router.post("/documents/{doc_id}/batch")
def commit_many(doc_id: str, request: BatchIn):
    """Several edits as one step of the history, for search and replace."""
    doc = store.get(doc_id)
    review.batch(doc, [e.model_dump() for e in request.edits], request.label)
    return doc.public()


@router.post("/documents/{doc_id}/reset")
def reset(doc_id: str, page: int | None = Query(None, ge=0)):
    doc = store.get(doc_id)
    review.reset(doc, page)
    return doc.public()


@router.put("/documents/{doc_id}/pages/{n}/regions/{rid}/text")
def correct(doc_id: str, n: int, rid: str, fixed: TextIn):
    """Correct what was read. The page keeps its looks."""
    doc = store.get(doc_id)
    return dict(regions=review.correct(doc, n, rid, fixed.text), doc=doc.public())


@router.put("/documents/{doc_id}/pages/{n}/regions/{rid}/note")
def annotate(doc_id: str, n: int, rid: str, note: TextIn):
    """Show a correction as a note beside the text. An empty text removes it."""
    doc = store.get(doc_id)
    review.annotate(doc, n, rid, note.text)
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
    data, media, name = export(doc, request.format, request.page, request.quality, request.label,
                               request.searchable)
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
