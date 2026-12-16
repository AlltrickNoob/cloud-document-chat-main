from io import BytesIO
import zipfile

import pytest
from quart.datastructures import FileStorage

import local_backend


@pytest.mark.asyncio
async def test_local_upload_accepts_supported_file_types(tmp_path, monkeypatch):
    monkeypatch.setattr(local_backend, "UPLOAD_DIR", tmp_path)

    async with local_backend.app.test_client() as client:
        for extension in local_backend.ALLOWED_EXTENSIONS:
            response = await client.post(
                "/upload",
                files={
                    "file": FileStorage(
                        BytesIO(b"test content"),
                        filename=f"test{extension}",
                    )
                },
            )
            assert response.status_code == 200

        response = await client.get("/list_uploaded")

    assert set(await response.get_json()) == {
        f"test{extension}" for extension in local_backend.ALLOWED_EXTENSIONS
    }


@pytest.mark.asyncio
async def test_local_upload_rejects_unsupported_file_type(tmp_path, monkeypatch):
    monkeypatch.setattr(local_backend, "UPLOAD_DIR", tmp_path)

    async with local_backend.app.test_client() as client:
        response = await client.post(
            "/upload",
            files={"file": FileStorage(BytesIO(b"not allowed"), filename="test.exe")},
        )

    assert response.status_code == 400
    assert (await response.get_json())["message"] == "This file type is not supported"


def test_read_documents_extracts_docx_text(tmp_path, monkeypatch):
    monkeypatch.setattr(local_backend, "UPLOAD_DIR", tmp_path)
    document_path = tmp_path / "guide.docx"
    with zipfile.ZipFile(document_path, "w") as document:
        document.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Word content</w:t></w:r></w:p></w:body></w:document>",
        )

    chunks = local_backend.read_documents()

    assert chunks == [
        {"text": "Word content", "filename": "guide.docx", "page": 1}
    ]
