import os
import io
from typing import List, Dict

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload


class GoogleDriveService:
    SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

    GOOGLE_MIME_EXPORT = {
        "application/vnd.google-apps.document": ("application/pdf", ".pdf"),
        "application/vnd.google-apps.spreadsheet": (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".xlsx",
        ),
        "application/vnd.google-apps.presentation": (
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            ".pptx",
        ),
    }

    def __init__(
        self,
        credentials_file: str = "credentials.json",
        token_file: str = "token.json",
    ):
        self.credentials_file = credentials_file
        self.token_file = token_file
        self.service = self._authenticate()

    # -----------------------------
    # Authentication
    # -----------------------------
    def _authenticate(self):
        creds = None

        if os.path.exists(self.token_file):
            creds = Credentials.from_authorized_user_file(self.token_file, self.SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_file, self.SCOPES
                )
                creds = flow.run_local_server(port=0)

            with open(self.token_file, "w") as f:
                f.write(creds.to_json())

        return build("drive", "v3", credentials=creds)

    # -----------------------------
    # List files
    # -----------------------------
    def list_files_in_folder(self, folder_id: str) -> List[Dict]:
        files = []
        page_token = None

        while True:
            response = (
                self.service.files()
                .list(
                    q=f"'{folder_id}' in parents and trashed=false",
                    fields="nextPageToken, files(id,name,mimeType,parents)",
                    pageToken=page_token,
                )
                .execute()
            )

            files.extend(response.get("files", []))
            page_token = response.get("nextPageToken")

            if not page_token:
                break

        return files

    # -----------------------------
    # Local file check
    # -----------------------------
    @staticmethod
    def _local_file_exists(dest_dir: str, filename: str) -> bool:
        return os.path.exists(os.path.join(dest_dir, filename))

    # -----------------------------
    # Download single file (if missing)
    # -----------------------------
    def download_file_if_missing(
        self,
        file: Dict,
        dest_dir: str,
    ):
        mime = file.get("mimeType")
        file_id = file["id"]
        name = file.get("name", "unknown")

        # Skip folders
        if mime == "application/vnd.google-apps.folder":
            return

        os.makedirs(dest_dir, exist_ok=True)

        # Google Docs → export
        if mime in self.GOOGLE_MIME_EXPORT:
            export_mime, ext = self.GOOGLE_MIME_EXPORT[mime]
            filename = name + ext

            if self._local_file_exists(dest_dir, filename):
                return

            request = self.service.files().export_media(
                fileId=file_id,
                mimeType=export_mime,
            )
        else:
            filename = name

            if self._local_file_exists(dest_dir, filename):
                return

            request = self.service.files().get_media(fileId=file_id)

        path = os.path.join(dest_dir, filename)

        with io.FileIO(path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()

        print(f"⬇️ Downloaded: {filename}")

    # -----------------------------
    # Public API: Sync folder
    # -----------------------------
    def sync_folder(
        self,
        folder_id: str,
        dest_dir: str,
    ):
        files = self.list_files_in_folder(folder_id)

        print(f"📂 Found {len(files)} files on Drive")

        for file in files:
            self.download_file_if_missing(file, dest_dir)

        print("✅ Sync completed")


class UserDriveManager:
    def __init__(self, base_sync_dir: str, user_id: str):
        self.base_sync_dir = base_sync_dir
        self.user_id = user_id

        self.drive_asset_file_path = "./drive_asset"

    def sync_user_drive(self):

        credentials_file = os.path.join(
            self.drive_asset_file_path, self.user_id, "credentials.json"
        )
        token_file = os.path.join(
            self.drive_asset_file_path, self.user_id, "token.json"
        )

        with open(
            self.drive_asset_file_path + f"/{self.user_id}/folder_id.json", "r"
        ) as f:
            import json

            drive_cfg = json.load(f)
            folder_id = drive_cfg["token"]

        drive = GoogleDriveService(
            credentials_file=credentials_file,
            token_file=token_file,
        )

        user_dir = os.path.join(self.base_sync_dir, self.user_id)

        drive.sync_folder(
            folder_id=folder_id,
            dest_dir=user_dir,
        )


if __name__ == "__main__":
    drive = GoogleDriveService()

    drive.sync_folder(
        folder_id="1ftl3NosRpwv81Jf7hHzxyZ_cjZMHg3Bk",
        dest_dir="./uploaded_docs",
    )
