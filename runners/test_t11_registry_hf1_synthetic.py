"""P10-T11 registry HF1 collision/rollback synthetic tests (no real PSG data)."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'directives'))
from test_t11_registry_synthetic import main as base_synthetic_tests
from run_t11_registry_hf1 import (
    FINAL_MANIFEST, LEGACY_MANIFEST, TARGETS,
    publish_exclusive, manifest_text
)


def expect_file_exists(fn):
    try:
        fn()
    except FileExistsError:
        return
    raise AssertionError('COLLISION_MUST_FAIL_CLOSED')


def main():
    base_synthetic_tests()
    assert str(TARGETS['manifest']).replace('\\','/').endswith(FINAL_MANIFEST)
    assert FINAL_MANIFEST != LEGACY_MANIFEST

    with tempfile.TemporaryDirectory(prefix='t11-registry-hf1-test-') as name:
        root = Path(name)
        legacy = root / LEGACY_MANIFEST
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy_bytes = b'EXISTING CANONICAL MANIFEST MUST NOT BE ALTERED\n'
        legacy.write_bytes(legacy_bytes)
        observed_sha=hashlib.sha256(legacy_bytes).hexdigest()
        payload = {
            'cache/t11/t11_registry.json': b'{}\n',
            'cache/t11/T11_DIRECTOR_HANDOVER.md': b'# Test\n',
            'paper/tables/t11/TableT11_ReviewSummary.csv': b'field,value\n',
        }
        payload[FINAL_MANIFEST] = manifest_text(
            {LEGACY_MANIFEST: observed_sha}, payload,
            {'directives/run_t11_registry_hf1.py':'a'*64})
        publish_exclusive(root,payload)
        assert legacy.read_bytes() == legacy_bytes
        assert all((root/rel).read_bytes() == content for rel,content in payload.items())
        assert observed_sha.encode() in (root/FINAL_MANIFEST).read_bytes()
        print('T11_REGISTRY_HF1_TEST_LEGACY_MANIFEST_PRESERVED=PASS')

        expect_file_exists(lambda:publish_exclusive(root,payload))
        assert legacy.read_bytes() == legacy_bytes
        print('T11_REGISTRY_HF1_TEST_REPLAY_REFUSES_OVERWRITE=PASS')

        (root/FINAL_MANIFEST).unlink()
        for rel in payload:
            if rel != FINAL_MANIFEST:
                (root/rel).unlink()
        payload_dir = root/'paper/tables/t11'
        payload_dir.mkdir(parents=True,exist_ok=True)
        collision=payload_dir/'TableT11_ReviewSummary.csv'
        collision.write_bytes(b'PRE-EXISTING REPORT\n')
        expect_file_exists(lambda:publish_exclusive(root,payload))
        assert collision.read_bytes() == b'PRE-EXISTING REPORT\n'
        assert not (root/'cache/t11/t11_registry.json').exists()
        print('T11_REGISTRY_HF1_TEST_PREEXISTING_OUTPUT_FAIL_CLOSED=PASS')
        collision.unlink()

        def inject_failure():
            raise RuntimeError('INJECTED_POSTCHECK_FAILURE')
        try:
            publish_exclusive(root,payload,postcheck=inject_failure)
        except RuntimeError as exc:
            assert 'INJECTED_POSTCHECK_FAILURE' in str(exc)
        else:
            raise AssertionError('INJECTED_FAILURE_MUST_ABORT')
        assert all(not (root/rel).exists() for rel in payload)
        assert legacy.read_bytes() == legacy_bytes
        print('T11_REGISTRY_HF1_TEST_ROLLBACK_OWN_FILES_ONLY=PASS')
    print('T11_REGISTRY_HF1_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;NO_INFERENCE=YES')

if __name__=='__main__':
    main()
