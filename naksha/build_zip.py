"""Produce the installable ZIP outside the host project."""
from pathlib import Path
import json
import sys
import zipfile


def build(output=None):
    root = Path(__file__).resolve().parent
    version = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))['version']
    target = Path(output) if output else root.parent / f'Naksha_v{version}.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if (not path.is_file() or '__pycache__' in path.parts or path.name.startswith(('test_', 'debug'))
                    or path.name == 'build_zip.py' or path.suffix in ('.pyc', '.pyo', '.lib', '.exp', '.obj')):
                continue
            info = zipfile.ZipInfo('naksha/' + path.relative_to(root).as_posix(), (2026, 12, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return target


if __name__ == '__main__':
    print(build(sys.argv[1] if len(sys.argv) > 1 else None))
