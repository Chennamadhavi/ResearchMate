"""Safe ZIP archive validation and PDF extraction for ResearchMate."""

from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable

MIN_PAPERS = 3
MAX_PAPERS = 5
MAX_ZIP_BYTES = 150 * 1024 * 1024  # 150 MB compressed upload cap
MAX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # 250 MB zip-bomb cap
MAX_SINGLE_PDF_BYTES = 50 * 1024 * 1024  # 50 MB per PDF


class ZipExtractionError(ValueError):
    """Raised when a ZIP archive is invalid, unsafe, or has wrong PDF counts."""


@dataclass(frozen=True)
class UploadedPDFBytes:
    """In-memory representation of a validated PDF upload."""

    filename: str
    content: bytes
    size_bytes: int


def _is_ignored_zip_entry(member_name: str) -> bool:
    """Return True for directory entries or macOS metadata artifacts."""
    normalized = member_name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        return True
    if "__MACOSX" in parts:
        return True
    if parts[-1].startswith("._") or parts[-1] == ".DS_Store":
        return True
    return False


def _validate_member_path(member_name: str) -> str:
    """Validate ZIP member path against path traversal and return safe basename."""
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("\\"):
        raise ZipExtractionError(
            f"Unsafe absolute path detected inside ZIP archive: '{member_name}'."
        )
    if ":" in normalized.split("/")[0]:
        raise ZipExtractionError(
            f"Unsafe drive-prefixed path detected inside ZIP archive: '{member_name}'."
        )
    posix_path = PurePosixPath(normalized)
    if ".." in posix_path.parts:
        raise ZipExtractionError(
            f"Path traversal sequence ('..') detected in ZIP entry: '{member_name}'."
        )
    basename = posix_path.name
    if not basename:
        raise ZipExtractionError(f"Invalid empty filename in ZIP entry: '{member_name}'.")
    return basename


def extract_pdfs_from_zip(
    zip_bytes: bytes,
    archive_name: str = "upload.zip",
    min_papers: int = MIN_PAPERS,
    max_papers: int = MAX_PAPERS,
) -> list[UploadedPDFBytes]:
    """Safely extract 3–5 PDF files from a ZIP archive in memory.

    Args:
        zip_bytes: Raw bytes of the uploaded ZIP archive.
        archive_name: Original filename for error reporting.
        min_papers: Minimum allowed PDF count (default 3).
        max_papers: Maximum allowed PDF count (default 5).

    Returns:
        List of ``UploadedPDFBytes`` objects.

    Raises:
        ZipExtractionError: If the archive is empty, corrupted, unsafe, or
            does not contain between ``min_papers`` and ``max_papers`` PDFs.
    """
    if not zip_bytes:
        raise ZipExtractionError(f"Uploaded ZIP archive '{archive_name}' is empty.")

    if len(zip_bytes) > MAX_ZIP_BYTES:
        raise ZipExtractionError(
            f"ZIP archive '{archive_name}' exceeds the maximum allowed size "
            f"of {MAX_ZIP_BYTES // (1024 * 1024)} MB."
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ZipExtractionError(
            f"Corrupted or invalid ZIP archive '{archive_name}': {exc}"
        ) from exc

    extracted: list[UploadedPDFBytes] = []
    seen_names: set[str] = set()
    total_uncompressed = 0

    with zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ZipExtractionError(
                f"ZIP archive '{archive_name}' failed CRC integrity check at entry '{bad_member}'."
            )

        for info in zf.infolist():
            if info.is_dir() or _is_ignored_zip_entry(info.filename):
                continue

            safe_name = _validate_member_path(info.filename)

            # Reject symlinks inside ZIP (Unix mode 0120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ZipExtractionError(
                    f"Symbolic link entry '{info.filename}' is not permitted in ZIP archives."
                )

            if not safe_name.lower().endswith(".pdf"):
                continue

            if info.file_size <= 0:
                raise ZipExtractionError(
                    f"PDF '{safe_name}' inside '{archive_name}' is empty (0 bytes)."
                )
            if info.file_size > MAX_SINGLE_PDF_BYTES:
                raise ZipExtractionError(
                    f"PDF '{safe_name}' inside '{archive_name}' exceeds "
                    f"{MAX_SINGLE_PDF_BYTES // (1024 * 1024)} MB."
                )

            total_uncompressed += info.file_size
            if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                raise ZipExtractionError(
                    f"Uncompressed contents of '{archive_name}' exceed the "
                    f"{MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB safety limit."
                )

            # Disambiguate identical basenames from different subfolders
            unique_name = safe_name
            counter = 2
            while unique_name.lower() in seen_names:
                stem, ext = os.path.splitext(safe_name)
                unique_name = f"{stem}_{counter}{ext}"
                counter += 1
            seen_names.add(unique_name.lower())

            raw_pdf = zf.read(info)
            if not raw_pdf:
                raise ZipExtractionError(
                    f"PDF '{safe_name}' inside '{archive_name}' could not be read or is empty."
                )
            extracted.append(
                UploadedPDFBytes(
                    filename=unique_name,
                    content=raw_pdf,
                    size_bytes=len(raw_pdf),
                )
            )

    if len(extracted) < min_papers:
        raise ZipExtractionError(
            f"ZIP archive '{archive_name}' contains {len(extracted)} PDF file(s). "
            f"At least {min_papers} valid PDF papers are required."
        )
    if len(extracted) > max_papers:
        raise ZipExtractionError(
            f"ZIP archive '{archive_name}' contains {len(extracted)} PDF files. "
            f"At most {max_papers} PDF papers are allowed."
        )

    return extracted


def validate_uploaded_pdf_files(
    files: Iterable[tuple[str, bytes]],
    min_papers: int = MIN_PAPERS,
    max_papers: int = MAX_PAPERS,
) -> list[UploadedPDFBytes]:
    """Validate a collection of directly uploaded (filename, bytes) PDF tuples."""
    file_list = list(files)
    if len(file_list) < min_papers:
        raise ValueError(
            f"Received {len(file_list)} PDF file(s). Please upload between "
            f"{min_papers} and {max_papers} academic research papers."
        )
    if len(file_list) > max_papers:
        raise ValueError(
            f"Received {len(file_list)} PDF files. Maximum allowed is {max_papers} papers."
        )

    validated: list[UploadedPDFBytes] = []
    seen_names: set[str] = set()
    for raw_name, raw_bytes in file_list:
        safe_name = os.path.basename(raw_name.strip())
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError(f"Unsupported file type for '{raw_name}'. Only PDF files are accepted.")
        if not raw_bytes:
            raise ValueError(f"Uploaded file '{safe_name}' is empty (0 bytes).")
        if len(raw_bytes) > MAX_SINGLE_PDF_BYTES:
            raise ValueError(
                f"Uploaded file '{safe_name}' exceeds {MAX_SINGLE_PDF_BYTES // (1024 * 1024)} MB."
            )
        if not raw_bytes.lstrip()[:5].startswith(b"%PDF-"):
            raise ValueError(
                f"File '{safe_name}' does not have a valid PDF header and cannot be processed."
            )

        unique_name = safe_name
        counter = 2
        while unique_name.lower() in seen_names:
            stem, ext = os.path.splitext(safe_name)
            unique_name = f"{stem}_{counter}{ext}"
            counter += 1
        seen_names.add(unique_name.lower())

        validated.append(
            UploadedPDFBytes(
                filename=unique_name,
                content=raw_bytes,
                size_bytes=len(raw_bytes),
            )
        )
    return validated
