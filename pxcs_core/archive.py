"""Public archive API. Implementations depend on focused modules, never this facade."""
from __future__ import annotations

from .models import (
    CreateOptions,
    CreateStats,
    ExtractStats,
    VerifyStats,
    EstimateStats,
    ImageProbe,
    WorkItem,
)
from .scan import (
    _variant_key,
    _is_pxcs_artifact,
    _is_archive_artifact,
    _probe_image,
    _order_work_items,
    _source_ext,
    _source_format,
    _RAW_IMAGE_FORMATS,
    _LOSSLESS_FORMATS,
)
from .restore import (
    _expand_ref_to_mode,
    _ImageResolver,
    _original_bytes,
    _unpack_jpeg,
    _raw_payload_for_image,
)
from .extract import (
    default_output_dir,
    _format_supports,
    _choose_format,
    _safe_set_mtime,
    _atomic_save_image,
    _match_names,
    _extract_file,
    _extract_image,
    _print_progress,
    _planned_target,
    plan_extraction,
    _extract_one,
    _extract_range,
    extract_archive,
)
from .verify import (_verify_entry, _verify_range, verify_archive, VERIFY_LEVELS)
from .listing import (_fmt_image, archive_banner, list_entries, archive_info)
from .estimate import (_file_sha256, _count_duplicate_files, _percentile, estimate_archive)
from .creation.entry import (_crypto_params, summary_text, _make_entry, _compress_file)
from .creation import (create_archive)
from .container import (PxcsFormatError)


__all__ = ["CreateOptions", "CreateStats", "ExtractStats", "VerifyStats", "EstimateStats",
    "create_archive", "extract_archive", "verify_archive", "estimate_archive",
    "list_entries", "archive_info", "default_output_dir", "plan_extraction"]
