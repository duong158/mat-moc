"""Local HTTP interface shared with the Matmoc desktop app."""
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from gallery import (
    MAX_BATCH, MAX_PHOTO_BYTES, FaceDirectory, Match, PhotoAlreadySaved, Profile,
    ProfileNotFound, read_photo_bytes,
)


class RenameProfile(BaseModel):
    name: str = Field(min_length=1, max_length=100)


def uploaded_photos(files):
    if not 1 <= len(files) <= MAX_BATCH:
        raise ValueError(f"Chọn từ 1 đến {MAX_BATCH} ảnh.")
    return [(file.filename or "Ảnh tải lên", read_photo_bytes(file.file)) for file in files]


def create_app(db_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.directory = FaceDirectory(db_path)
        yield

    app = FastAPI(title="Matmoc", lifespan=lifespan)

    @app.middleware("http")
    async def local_requests(request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "API chỉ chấp nhận yêu cầu cùng nguồn."}, 403)
        if request.method in {"POST", "PATCH"}:
            size = request.headers.get("content-length", "")
            if not size.isascii() or not size.isdecimal():
                return JSONResponse({"detail": "Cần cung cấp kích thước yêu cầu."}, 411)
            limit = MAX_BATCH * MAX_PHOTO_BYTES + 65536
            if request.url.path == "/search":
                limit = MAX_PHOTO_BYTES + 65536
            if len(size) > 10 or int(size) > limit:
                return JSONResponse({"detail": "Yêu cầu vượt quá dung lượng cho phép."}, 413)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(ProfileNotFound)
    async def missing_profile(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid_photo_or_name(request, error):
        status = 409 if isinstance(error, PhotoAlreadySaved) else 422
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.get("/profiles")
    def profiles(request: Request) -> list[Profile]:
        return request.app.state.directory.profiles()

    @app.post("/profiles", status_code=201)
    def enroll(request: Request, name: Annotated[str, Form(min_length=1, max_length=100)],
               photos: Annotated[list[UploadFile], File()]) -> Profile:
        return request.app.state.directory.enroll(uploaded_photos(photos), name=name)

    @app.post("/profiles/{profile_id}/samples")
    def add_samples(profile_id: int, request: Request,
                    photos: Annotated[list[UploadFile], File()]) -> Profile:
        return request.app.state.directory.enroll(uploaded_photos(photos), profile_id=profile_id)

    @app.patch("/profiles/{profile_id}")
    def rename(profile_id: int, update: RenameProfile, request: Request) -> Profile:
        return request.app.state.directory.rename(profile_id, update.name)

    @app.delete("/profiles/{profile_id}", status_code=204)
    def delete(profile_id: int, request: Request) -> Response:
        request.app.state.directory.delete(profile_id)
        return Response(status_code=204)

    @app.post("/search")
    def search(request: Request, photo: Annotated[UploadFile, File()]) -> Match:
        directory = request.app.state.directory
        [(_, vector, _)] = directory.encode(uploaded_photos([photo]))
        return directory.search(vector)

    return app


app = create_app()
