"""تحميل الإعدادات، حلّ المسارات، تهيئة التسجيل (logging) وإنشاء المجلدات.

كل الوحدات في المشروع تستخدم هذه الوحدة بدل قراءة config.yaml مباشرة،
وبذلك تعمل الأوامر من أي مجلد (جذر المستودع أو أي مجلد فرعي).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping

import yaml

#: جذر المشروع = المجلد الأب لمجلد src
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_NAME = "config.yaml"

_LOGGING_CONFIGURED = False


class ConfigError(RuntimeError):
    """خطأ في ملف الإعدادات أو في أحد مفاتيحه المطلوبة."""


def default_config_path() -> Path:
    """مسار config.yaml الافتراضي بجوار setup_project.py."""
    return PROJECT_ROOT / DEFAULT_CONFIG_NAME


def resolve_path(value: str | Path, base: Path | None = None) -> Path:
    """يحوّل مساراً نسبياً إلى مسار مطلق بالنسبة لجذر المشروع."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base or PROJECT_ROOT) / path


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """يقرأ config.yaml ويتحقق من صحته.

    ``config_path=None`` يعني استخدام config.yaml في جذر المشروع، وليس
    الملف الموجود في مجلد العمل الحالي.
    """
    if config_path is None:
        path = default_config_path()
    else:
        path = Path(config_path).expanduser()
        if not path.is_absolute() and not path.exists():
            path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"ملف الإعدادات غير موجود: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ConfigError(f"صيغة {path} غير صالحة: يجب أن يكون قاموساً (mapping).")
    cfg["_config_path"] = str(path)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def cfg_get(cfg: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """قراءة مفتاح متداخل مثل ``paths.chunks_json`` مع قيمة افتراضية."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def require(cfg: Mapping[str, Any], dotted_key: str) -> Any:
    """مثل :func:`cfg_get` لكنه يرفع خطأ واضحاً عند غياب المفتاح."""
    sentinel = object()
    value = cfg_get(cfg, dotted_key, sentinel)
    if value is sentinel:
        raise ConfigError(f"المفتاح المطلوب غير موجود في config.yaml: {dotted_key}")
    return value


def path_from_config(cfg: Mapping[str, Any], dotted_key: str) -> Path:
    """يرجع مساراً مطلقاً لمفتاح مسار داخل قسم ``paths``."""
    raw = require(cfg, dotted_key)
    return resolve_path(raw)


def setup_logging(level_name: str = "INFO") -> None:
    """تهيئة التسجيل مرة واحدة لكل عملية تشغيل."""
    global _LOGGING_CONFIGURED
    level = getattr(logging, str(level_name).upper(), logging.INFO)
    if _LOGGING_CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    _LOGGING_CONFIGURED = True


def ensure_directories(cfg: Mapping[str, Any]) -> List[Path]:
    """ينشئ كل مجلدات المخرجات المذكورة في الإعدادات ويرجعها."""
    keys: Iterable[str] = (
        "paths.raw_dir",
        "paths.processed_dir",
        "paths.finetune_dir",
        "paths.chroma_dir",
        "paths.lora_output_dir",
    )
    created: List[Path] = []
    for key in keys:
        raw = cfg_get(cfg, key)
        if not raw:
            continue
        directory = resolve_path(raw)
        directory.mkdir(parents=True, exist_ok=True)
        created.append(directory)
    # مجلد الأشكال والرسوم المستخرجة من PDF
    figures = cfg_get(cfg, "paths.processed_dir")
    if figures:
        (resolve_path(figures) / "figures").mkdir(parents=True, exist_ok=True)
    return created


def write_yaml(cfg: MutableMapping[str, Any], path: str | Path) -> Path:
    """يكتب قاموس إعدادات إلى ملف YAML (يُستخدم في الاختبارات)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(clean, handle, allow_unicode=True, sort_keys=False)
    return target
