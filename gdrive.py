"""Google Drive API integration with OAuth 2.0 for downloading source videos and uploading reels."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from reel_maker.pipeline import RenderedStoryResult

# Full Drive scope allows downloading any Drive link the authenticated user can access,
# creating the "Reels Output" folder, uploading finished reels, and creating share links.
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]

DEFAULT_CREDENTIALS_FILE = "credentials.json"
DEFAULT_TOKEN_FILE = "token.json"
DEFAULT_OUTPUT_FOLDER = "Reels Output"
CHUNK_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

_DRIVE_HOSTS = {
    "drive.google.com",
    "docs.google.com",
    "drive.usercontent.google.com",
}

_FILE_ID_PATTERNS = (
    re.compile(r"/file/d/([a-zA-Z0-9_-]{10,})"),
    re.compile(r"/d/([a-zA-Z0-9_-]{10,})"),
)
_FOLDER_ID_PATTERN = re.compile(r"/folders/([a-zA-Z0-9_-]{10,})")


@dataclass
class DriveUploadItem:
    """Metadata for a single uploaded file on Google Drive."""

    name: str
    file_id: str
    web_view_link: str


@dataclass
class DriveStoryUpload:
    """Upload details and share links for a single story reel."""

    index: int
    title: str
    folder_name: str
    folder_id: str
    folder_link: str
    reel_name: str
    reel_id: str
    reel_link: str
    extra_files: List[DriveUploadItem] = field(default_factory=list)


@dataclass
class DriveUploadSummary:
    """Complete summary of reels uploaded to the Google Drive output folder."""

    root_folder_name: str
    root_folder_id: str
    root_folder_link: str
    stories: List[DriveStoryUpload] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_drive_url(value: str) -> bool:
    """Return True if `value` looks like a Google Drive URL."""
    text = (value or "").strip()
    if not text.lower().startswith(("http://", "https://")):
        return False
    parsed = urlparse(text)
    host = (parsed.hostname or "").lower()
    return host in _DRIVE_HOSTS or host.endswith(".drive.google.com")


def is_drive_folder_url(value: str) -> bool:
    """Return True if `value` is a Google Drive folder link (e.g. drive.google.com/drive/folders/<ID>)."""
    if not is_drive_url(value):
        return False
    return bool(_FOLDER_ID_PATTERN.search(urlparse(value.strip()).path))


def extract_drive_folder_id(url: str) -> str:
    """Extract the folder ID from a Google Drive folder sharing URL."""
    match = _FOLDER_ID_PATTERN.search(urlparse((url or "").strip()).path)
    if not match:
        raise ValueError(f"Could not extract a Google Drive folder ID from URL: {url}")
    return match.group(1)


def extract_drive_file_id(url_or_id: str) -> str:
    """Extract the Google Drive file ID from common Drive sharing/download URLs."""
    text = (url_or_id or "").strip()
    if not text:
        raise ValueError("Google Drive link cannot be empty.")

    if is_drive_url(text):
        parsed = urlparse(text)
        if "/folders/" in parsed.path:
            raise ValueError(
                "The pasted Google Drive URL points to a folder, not a video file. "
                "Please paste a direct link to the video file."
            )
        for pattern in _FILE_ID_PATTERNS:
            match = pattern.search(parsed.path)
            if match:
                return match.group(1)

        query = parse_qs(parsed.query)
        file_ids = query.get("id")
        if file_ids and file_ids[0].strip():
            return file_ids[0].strip()

        raise ValueError(
            f"Could not extract a Google Drive file ID from URL: {text}\n"
            "Expected a link like https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing"
        )

    # Allow raw Drive file IDs if explicitly passed.
    if re.fullmatch(r"[a-zA-Z0-9_-]{15,}", text):
        return text

    raise ValueError(f"Not a valid Google Drive link or file ID: {text}")


def _sanitize_filename(name: str, fallback: str = "drive_video.mp4") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip())
    cleaned = cleaned.strip(". ")
    if not cleaned:
        return fallback
    if "." not in cleaned:
        cleaned += ".mp4"
    return cleaned


def _escape_drive_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def authenticate_drive(
    credentials_path: Optional[Path] = None,
    token_path: Optional[Path] = None,
) -> Any:
    """Authenticate with Google Drive API v3 using OAuth 2.0 Desktop flow."""
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError(
            "Google Drive dependencies are missing. Install them inside your virtual environment:\n"
            "  pip install google-api-python-client google-auth-oauthlib google-auth-httplib2"
        ) from exc

    cred_file = Path(
        credentials_path
        or os.environ.get("GOOGLE_DRIVE_CREDENTIALS")
        or DEFAULT_CREDENTIALS_FILE
    )
    tok_file = Path(
        token_path
        or os.environ.get("GOOGLE_DRIVE_TOKEN")
        or DEFAULT_TOKEN_FILE
    )

    # Support cloud secrets (e.g. free Hugging Face Space Secrets) without committing JSON files.
    env_tok_json = os.environ.get("GOOGLE_DRIVE_TOKEN_JSON", "").strip()
    if env_tok_json and not tok_file.is_file():
        tok_file.parent.mkdir(parents=True, exist_ok=True)
        tok_file.write_text(env_tok_json, encoding="utf-8")
    env_cred_json = os.environ.get("GOOGLE_DRIVE_CREDENTIALS_JSON", "").strip()
    if env_cred_json and not cred_file.is_file():
        cred_file.parent.mkdir(parents=True, exist_ok=True)
        cred_file.write_text(env_cred_json, encoding="utf-8")

    creds = None
    if tok_file.is_file():
        creds = Credentials.from_authorized_user_file(str(tok_file), DRIVE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not cred_file.is_file():
                raise FileNotFoundError(
                    f"Google OAuth client secrets file not found: {cred_file.resolve()}\n"
                    "To set up Google Drive OAuth:\n"
                    "  1. Open Google Cloud Console -> APIs & Services -> Enable 'Google Drive API'.\n"
                    "  2. Configure the OAuth consent screen (add your email as a Test User).\n"
                    "  3. Create Credentials -> OAuth client ID -> Application type: Desktop app.\n"
                    f"  4. Download the JSON file and save it as '{cred_file}' (or pass --gdrive-credentials)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(cred_file), DRIVE_SCOPES)
            creds = flow.run_local_server(port=0)

        tok_file.parent.mkdir(parents=True, exist_ok=True)
        tok_file.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds)


class GoogleDriveClient:
    """High-level helper around Google Drive API v3 for video download and reel upload."""

    def __init__(self, service: Any) -> None:
        self.service = service

    @classmethod
    def from_oauth(
        cls,
        credentials_path: Optional[Path] = None,
        token_path: Optional[Path] = None,
    ) -> "GoogleDriveClient":
        service = authenticate_drive(
            credentials_path=credentials_path,
            token_path=token_path,
        )
        return cls(service)

    def download_video(self, url_or_id: str, dest_dir: Path) -> Path:
        """Download a video file from Google Drive into `dest_dir` and return its local path."""
        from googleapiclient.http import MediaIoBaseDownload

        file_id = extract_drive_file_id(url_or_id)
        meta = (
            self.service.files()
            .get(fileId=file_id, fields="id, name, mimeType, size", supportsAllDrives=True)
            .execute()
        )
        mime_type = str(meta.get("mimeType") or "")
        if mime_type == "application/vnd.google-apps.folder":
            raise ValueError(
                f"Drive ID '{file_id}' is a folder, not a video file. Please provide a video link."
            )
        if mime_type.startswith("application/vnd.google-apps."):
            raise ValueError(
                f"Drive ID '{file_id}' has unsupported Google Docs MIME type '{mime_type}'."
            )

        safe_name = _sanitize_filename(meta.get("name") or f"{file_id}.mp4")
        dest_dir = Path(dest_dir).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / safe_name

        size_bytes = int(meta["size"]) if meta.get("size") else None
        size_label = f" ({size_bytes / (1024 * 1024):.1f} MB)" if size_bytes else ""
        print(f"      Downloading '{safe_name}'{size_label} from Google Drive...")

        request = self.service.files().get_media(fileId=file_id, supportsAllDrives=True)
        last_pct = -1
        try:
            with io.FileIO(str(dest_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=CHUNK_SIZE_BYTES)
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if status is not None:
                        pct = int(status.progress() * 100)
                        if pct >= last_pct + 10 or done:
                            print(f"      Download progress: {pct}%")
                            last_pct = pct
        except Exception:
            if dest_path.exists():
                dest_path.unlink()
            raise

        print(f"      Saved source video to: {dest_path}")
        return dest_path

    def download_folder_videos(
        self,
        folder_url: str,
        dest_dir: Path,
        max_videos: int = 20,
    ) -> List[Path]:
        """Download up to `max_videos` video files from a Google Drive folder link."""
        folder_id = extract_drive_folder_id(folder_url)
        query = (
            f"'{_escape_drive_query(folder_id)}' in parents and "
            "mimeType contains 'video/' and trashed = false"
        )
        resp = (
            self.service.files()
            .list(
                q=query,
                spaces="drive",
                orderBy="name",
                fields="files(id, name, mimeType, size)",
                pageSize=max(1, min(50, int(max_videos))),
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            )
            .execute()
        )
        items = resp.get("files") or []
        if not items:
            raise RuntimeError(
                f"No video files were found inside Google Drive folder '{folder_id}'. "
                "Make sure the folder contains .mp4/.mov clips and your Drive account has access."
            )
        downloaded: List[Path] = []
        for item in items[:max_videos]:
            downloaded.append(self.download_video(item["id"], dest_dir))
        return downloaded

    def get_or_create_folder(
        self,
        folder_name: str,
        parent_id: Optional[str] = None,
    ) -> tuple[str, str]:
        """Return `(folder_id, web_view_link)` for an existing or newly created Drive folder."""
        escaped_name = _escape_drive_query(folder_name)
        parent_clause = (
            f"'{_escape_drive_query(parent_id)}' in parents"
            if parent_id
            else "'root' in parents"
        )
        query = (
            f"name = '{escaped_name}' and "
            "mimeType = 'application/vnd.google-apps.folder' and "
            f"{parent_clause} and trashed = false"
        )
        resp = (
            self.service.files()
            .list(
                q=query,
                spaces="drive",
                fields="files(id, name, webViewLink)",
                pageSize=5,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            )
            .execute()
        )
        existing = resp.get("files") or []
        if existing:
            folder = existing[0]
            folder_id = folder["id"]
            link = folder.get("webViewLink") or f"https://drive.google.com/drive/folders/{folder_id}"
            return folder_id, link

        body: dict[str, Any] = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            body["parents"] = [parent_id]

        created = (
            self.service.files()
            .create(body=body, fields="id, webViewLink", supportsAllDrives=True)
            .execute()
        )
        folder_id = created["id"]
        link = created.get("webViewLink") or f"https://drive.google.com/drive/folders/{folder_id}"
        return folder_id, link

    def ensure_share_link(
        self,
        file_id: str,
        make_public: bool = True,
        fallback_is_folder: bool = False,
    ) -> str:
        """Optionally grant 'anyone with link' reader permission and return the Drive share URL."""
        if make_public:
            try:
                self.service.permissions().create(
                    fileId=file_id,
                    body={"type": "anyone", "role": "reader"},
                    fields="id",
                    supportsAllDrives=True,
                ).execute()
            except Exception as exc:
                print(
                    f"      Warning: Could not set public 'anyone' permission on {file_id} "
                    f"({exc}). Returning restricted Drive link."
                )

        meta = (
            self.service.files()
            .get(fileId=file_id, fields="id, webViewLink", supportsAllDrives=True)
            .execute()
        )
        if meta.get("webViewLink"):
            return str(meta["webViewLink"])
        if fallback_is_folder:
            return f"https://drive.google.com/drive/folders/{file_id}"
        return f"https://drive.google.com/file/d/{file_id}/view?usp=sharing"

    def upload_file(
        self,
        local_path: Path,
        parent_folder_id: str,
        remote_name: Optional[str] = None,
        mime_type: Optional[str] = None,
        make_public: bool = True,
    ) -> DriveUploadItem:
        """Upload a local file to a Drive folder using resumable upload and return its share link."""
        from googleapiclient.http import MediaFileUpload

        local_path = Path(local_path)
        upload_name = remote_name or local_path.name
        guessed_mime = mime_type or mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"

        media = MediaFileUpload(
            str(local_path),
            mimetype=guessed_mime,
            resumable=True,
            chunksize=CHUNK_SIZE_BYTES,
        )
        body = {
            "name": upload_name,
            "parents": [parent_folder_id],
        }
        request = self.service.files().create(
            body=body,
            media_body=media,
            fields="id, name, webViewLink",
            supportsAllDrives=True,
        )

        response = None
        while response is None:
            _, response = request.next_chunk()

        file_id = response["id"]
        link = self.ensure_share_link(file_id, make_public=make_public, fallback_is_folder=False)
        return DriveUploadItem(name=upload_name, file_id=file_id, web_view_link=link)

    def upload_reels(
        self,
        results: List["RenderedStoryResult"],
        root_folder_name: str = DEFAULT_OUTPUT_FOLDER,
        make_public: bool = True,
    ) -> DriveUploadSummary:
        """Upload all rendered story reels to Google Drive under `root_folder_name`."""
        root_id, _ = self.get_or_create_folder(root_folder_name)
        root_link = self.ensure_share_link(
            root_id,
            make_public=make_public,
            fallback_is_folder=True,
        )

        uploaded_stories: List[DriveStoryUpload] = []
        for item in results:
            folder_name = item.folder.name
            story_folder_id, _ = self.get_or_create_folder(folder_name, parent_id=root_id)
            story_folder_link = self.ensure_share_link(
                story_folder_id,
                make_public=make_public,
                fallback_is_folder=True,
            )

            reel_remote_name = f"{folder_name}.mp4"
            print(f"      ({item.index}/{len(results)}) Uploading {reel_remote_name} -> '{root_folder_name}/{folder_name}/'")
            reel_upload = self.upload_file(
                local_path=item.video_path,
                parent_folder_id=story_folder_id,
                remote_name=reel_remote_name,
                mime_type="video/mp4",
                make_public=make_public,
            )

            extras: List[DriveUploadItem] = []
            for extra_path, mime in (
                (item.srt_path, "application/x-subrip"),
                (item.metadata_path, "application/json"),
            ):
                if extra_path.is_file():
                    extras.append(
                        self.upload_file(
                            local_path=extra_path,
                            parent_folder_id=story_folder_id,
                            remote_name=extra_path.name,
                            mime_type=mime,
                            make_public=make_public,
                        )
                    )

            # Record Drive share links back into local story metadata.json.
            if item.metadata_path.is_file():
                try:
                    meta = json.loads(item.metadata_path.read_text(encoding="utf-8"))
                    meta["google_drive"] = {
                        "root_folder": root_folder_name,
                        "folder_link": story_folder_link,
                        "reel_link": reel_upload.web_view_link,
                    }
                    item.metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                except Exception:
                    pass

            uploaded_stories.append(
                DriveStoryUpload(
                    index=item.index,
                    title=item.title,
                    folder_name=folder_name,
                    folder_id=story_folder_id,
                    folder_link=story_folder_link,
                    reel_name=reel_upload.name,
                    reel_id=reel_upload.file_id,
                    reel_link=reel_upload.web_view_link,
                    extra_files=extras,
                )
            )

        return DriveUploadSummary(
            root_folder_name=root_folder_name,
            root_folder_id=root_id,
            root_folder_link=root_link,
            stories=uploaded_stories,
        )


def print_share_links(summary: DriveUploadSummary) -> None:
    """Print a clean, copy-pasteable summary of Google Drive share links."""
    print("\n" + "=" * 72)
    print(f"Google Drive Folder ({summary.root_folder_name}):")
    print(f"  {summary.root_folder_link}")
    print("-" * 72)
    print("Finished Reel Share Links:")
    for story in summary.stories:
        print(f"  {story.index:02d}. {story.title}")
        print(f"      Reel:   {story.reel_link}")
        print(f"      Folder: {story.folder_link}")
    print("=" * 72)
