"""审计补偿队列（spool）：审计落库失败时的本地暂存与重放。

功能点：执行审计是只读广播——写失败绝不能改变工具执行结果，但也不能
把凭证丢掉。写失败时把记录塞进本地 spool（内存队列 + 可选 JSONL 落盘），
下一次审计操作前先尝试 flush 补写；成功的出队，失败的留在队列里。

约束：本模块只依赖标准库；线程安全（RLock）。
"""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AuditSpool:
    """审计补偿队列（功能点：落库失败的记录暂存 + 按序重放）。

    存储形态：
    - 内存：collections.deque 按插入顺序保存待补写记录；
    - 可选落盘：构造时传入 path 时，每次 append 追加一行 JSONL，
      flush 成功后重写文件（只保留仍未补写的记录），
      进程重启时从文件恢复未补写记录。
    """

    def __init__(self, path: Path | None = None) -> None:
        """初始化补偿队列。

        Args:
            path: 可选 JSONL 落盘路径；None 时仅内存暂存（进程退出即丢）。
        """
        self._path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._items: deque[dict[str, Any]] = deque()
        if self._path is not None:
            self._load_existing()

    def _load_existing(self) -> None:
        """启动时恢复上次遗留的待补写记录（坏行跳过并记日志）。"""
        assert self._path is not None
        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError:
            return
        for lineno, line in enumerate(raw.splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except ValueError:
                logger.warning(
                    "audit_spool_bad_line path=%s line=%d", self._path, lineno
                )
                continue
            if isinstance(item, dict) and "kind" in item and "payload" in item:
                self._items.append(item)
            else:
                logger.warning(
                    "audit_spool_bad_shape path=%s line=%d", self._path, lineno
                )

    def _rewrite_file_locked(self) -> None:
        """内部：按当前队列重写落盘文件（调用方需持锁）。"""
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._items:
            # 队列已清空：移除残留文件，避免下次启动误读
            try:
                self._path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - 取决于文件系统
                logger.warning("audit_spool_unlink_failed path=%s", self._path)
            return
        lines = [
            json.dumps(item, ensure_ascii=False, default=str) for item in self._items
        ]
        try:
            self._path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:  # pragma: no cover - 取决于文件系统
            logger.warning("audit_spool_write_failed path=%s", self._path)

    def append(self, kind: str, payload: dict[str, Any]) -> None:
        """把一条写入失败的审计记录入队（功能点：不丢证的第一道兜底）。

        Args:
            kind: 记录类型（"decision" / "execution"）。
            payload: 记录的可 JSON 化字典（如 model_dump(mode="json")）。
        """
        item = {"kind": kind, "payload": payload}
        with self._lock:
            self._items.append(item)
            if self._path is not None:
                try:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    with self._path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(item, ensure_ascii=False, default=str) + "\n"
                        )
                except OSError:  # pragma: no cover - 取决于文件系统
                    logger.warning("audit_spool_append_failed path=%s", self._path)

    def flush(self, writer: Callable[[str, dict[str, Any]], None]) -> int:
        """按入队顺序尝试补写；成功项出队，失败项保留（功能点：补偿重放）。

        Args:
            writer: 补写函数 (kind, payload) -> None；抛异常表示该条仍失败。

        Returns:
            本次成功补写的条数。
        """
        with self._lock:
            flushed = 0
            # 逐条尝试：遇到失败即停止（保持顺序语义，后面的记录不越过前面的）
            while self._items:
                item = self._items[0]
                try:
                    writer(str(item.get("kind", "")), dict(item.get("payload", {})))
                except Exception:  # noqa: BLE001 - 补偿队列不能外抛打断主流程
                    logger.warning("audit_spool_flush_failed pending=%d", len(self._items))
                    break
                self._items.popleft()
                flushed += 1
            if flushed:
                self._rewrite_file_locked()
            return flushed

    @property
    def pending(self) -> list[dict[str, Any]]:
        """当前待补写的记录列表（副本，功能点：观测与测试断言）。"""
        with self._lock:
            return [dict(item) for item in self._items]

    def __len__(self) -> int:
        """当前待补写记录条数。"""
        with self._lock:
            return len(self._items)


def derive_decision_spool_path(spool_path: Path | None) -> Path | None:
    """从执行审计 spool 路径派生决策审计 spool 路径（功能点：双审计各自补偿）。

    命名约定归属 audit 模块，避免 CLI 或其他入口复制路径规则。

    Args:
        spool_path: 执行审计补偿队列路径；None 时返回 None。

    Returns:
        决策审计补偿队列路径（如 audit.spool.jsonl -> audit.spool.decision.jsonl）。
    """
    if spool_path is None:
        return None
    resolved = Path(spool_path)
    return resolved.with_name(f"{resolved.stem}.decision{resolved.suffix}")


__all__ = ["AuditSpool", "derive_decision_spool_path"]
