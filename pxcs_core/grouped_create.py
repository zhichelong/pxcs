"""Compatibility imports for grouped creation internals. New code uses creation/."""
from __future__ import annotations

from .creation.grouped import create_grouped_archive
from .creation.commit import _write_result, _STREAM_FILE_THRESHOLD
from .creation.entry import _self_check_archive
from .creation.planning import (
    _file_thumbnail,
    _cluster_by_thumbnail,
    _split_similar_groups,
    _plan_reference_tree,
    _local_plan_depth,
    _cross_ref_modes_ok,
    _SIMILAR_THRESHOLD,
)
