"""对局记录和界面设置的文件存储。"""

from datetime import datetime
import json
import logging
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


logger = logging.getLogger(__name__)

_RE_MATCH_TS = re.compile(r"^match_(\d{8})_(\d{6})$")


def _resolve_date_time(match_id: str | None = None, timestamp: str | None = None) -> tuple[str, str]:
    if match_id:
        m = _RE_MATCH_TS.match(str(match_id).strip())
        if m:
            return m.group(1), m.group(2)
    if timestamp:
        try:
            dt = datetime.fromisoformat(str(timestamp))
            return dt.strftime("%Y%m%d"), dt.strftime("%H%M%S")
        except ValueError:
            pass
    now = datetime.now()
    return now.strftime("%Y%m%d"), now.strftime("%H%M%S")


class MatchStore:
    def __init__(self, root: Path):
        self.root = root
        self.prefs_path = root / "ui_prefs.json"
        self.history_path = root / "history.jsonl"

    def match_path(self, match_id: str | None = None, timestamp: str | None = None) -> Path:
        date_str, time_str = _resolve_date_time(match_id, timestamp)
        return self.root / date_str / f"{time_str}_log.json"

    def load_prefs(self) -> dict:
        try:
            data = json.loads(self.prefs_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            logger.warning("无法读取界面设置 %s：%s", self.prefs_path, error)
            return {}

    def save_prefs(self, **updates):
        prefs = self.load_prefs()
        prefs.update(updates)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            _write_json(self.prefs_path, prefs)
        except OSError as error:
            logger.warning("无法保存界面设置 %s：%s", self.prefs_path, error)

    @staticmethod
    def _read_match(path):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(record, dict):
                match_id = str(record.get("match_id") or f"match_{path.parent.name}_{path.stem.removesuffix('_log')}")
                return match_id, record
        except (OSError, ValueError) as error:
            logger.warning("无法读取对局记录 %s：%s", path, error)
        return None

    def iter_matches(self):
        for path in sorted(self.root.glob("*/*_log.json")):
            match = self._read_match(path)
            if match:
                yield match

    def load_match(self, match_id):
        if isinstance(match_id, str) and _RE_MATCH_TS.fullmatch(match_id):
            path = self.match_path(match_id)
            if path.is_file():
                match = self._read_match(path)
                if match and match[0] == match_id:
                    return match[1]
        # 兼容文件名与对局 ID 不一致的旧记录。
        return next((rec for mid, rec in self.iter_matches() if mid == match_id), None)

    def iter_history(self):
        try:
            with self.history_path.open(encoding="utf-8") as history:
                for line in history:
                    yield json.loads(line)
        except FileNotFoundError:
            return

    def save_match(self, record, board_image=None, settle_image=None, summary=None):
        """仅按对局日期与时间保存 JSON 日志（不保存对局图像）。"""
        path = self.match_path(record.get("match_id"), record.get("timestamp"))
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, record, indent=2)
        if summary is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as history:
                history.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return path

    def add_settled_board(self, match_id, board):
        path = self.match_path(match_id)
        if not path.is_file():
            path = next(
                (
                    p
                    for p in sorted(self.root.glob("*/*_log.json"))
                    if json.loads(p.read_text(encoding="utf-8")).get("match_id") == match_id
                ),
                path,
            )
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("settled_board") or {}).get("status") == "complete":
            return False
        if board["box_value"] != (record.get("settle") or {}).get("box_value"):
            return False
        record["settled_board"] = board
        _write_json(path, record, indent=2)
        return True


def _write_json(path, data, *, indent=None):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(data, temporary, ensure_ascii=False, indent=indent)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
