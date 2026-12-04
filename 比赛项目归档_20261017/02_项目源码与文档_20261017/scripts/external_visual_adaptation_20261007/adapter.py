"""Read-only prefix reuse for the external branch, with its own receipt and namespace rules.

The delivery adapter already verifies every item hash, coordinate set, tensor contract and the
null warm initialization; this module wraps it with the external-branch rules of plan §7: the
receipt is namespaced, only the prefix may be reused (the last two blocks changed, so frozen
features and ROI features are not applicable), selected-view gradients and ROI stay on original
RGB, and member names from another namespace are refused. Old manifests and seals are never
modified.
"""
from pathlib import Path

from .common import (EXTERNAL_NAMESPACE, NAMESPACES, InputError, IsolationError, refuse_collisions)
from .schema import PREFIX_RECEIPT_SCOPE, validate_prefix_receipt

RECEIPT_KEYS = ('old_manifest_sha256', 'old_prepared_sha256', 'weights_sha256', 'config_sha256',
                'prefix_parameter_sha256', 'policy', 'items', 'tensor_files_verified',
                'tensor_bytes_verified', 'tensor_shapes', 'roi_access_policy')


def open_prefix(cache_root, prepared, weights, records, *, namespace, official_names=None,
                allowlist_members=None, shapes=None, verify_all=True, limit=None):
    """Verify the cache against `records` and return (reader, namespaced prefix receipt)."""
    from scripts.f1_candidate_delivery_20261007.cache_reuse import open_cache
    if namespace not in NAMESPACES:
        raise InputError('Unknown namespace: ' + str(namespace))
    names = [record['file_name'] for record in records]
    if len(set(names)) != len(names):
        raise InputError('Duplicate member in the prefix request')
    if namespace == EXTERNAL_NAMESPACE and allowlist_members is not None:
        outside = sorted(set(names) - set(allowlist_members))
        if outside:
            raise IsolationError('Prefix request holds members outside the allowlist: ' + ','.join(outside[:5]))
    if official_names is not None:
        refuse_collisions(names if namespace == EXTERNAL_NAMESPACE else official_names,
                          official_names if namespace == EXTERNAL_NAMESPACE else names)
    reader, receipt = open_cache(cache_root, prepared, weights, records, shapes=shapes,
                                 verify_all=verify_all, limit=limit)
    namespaced = {'scope': PREFIX_RECEIPT_SCOPE, 'namespace': namespace, 'pass': True,
                  'cache_root': receipt['cache_root'], 'initial_sha256': None,
                  'last_layers_reused': False, 'frozen_features_reused': False,
                  'roi_features_reused': False, 'original_rgb_gradients': True, 'original_rgb_roi': True,
                  'provenance_only_not_reverified': receipt['provenance_only_not_reverified'],
                  'delivery_receipt': {key: receipt[key] for key in RECEIPT_KEYS}}
    for key in RECEIPT_KEYS:
        namespaced[key] = receipt[key]
    validate_prefix_receipt(namespaced, namespace=namespace)
    return reader, namespaced


def prefix_payload_bytes(members, *, views=21, hidden=768, patch_grid=576, dtype_bytes=4):
    """The plan's capacity arithmetic, recomputed rather than quoted."""
    return int(members) * int(views) * int(patch_grid) * int(hidden) * int(dtype_bytes)


def receipt_path(out, namespace):
    return Path(out) / f'prefix_reuse_receipt_{namespace}_20261007.json'
