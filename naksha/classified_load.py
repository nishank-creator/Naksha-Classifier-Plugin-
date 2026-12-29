"""Make loading an original block use its Naksha_Classified copy.

PRJ classification writes ``Naksha_Classified/<block>`` beside each block
and leaves the original unchanged. This hook redirects Naksha's point-cloud
open path to that copy when it exists, so opening the original PRJ or block
shows the classified result. The hook is installed only while the plugin is
loaded and is removed on unload.
"""
import functools
import os

_INSTALLED = []


def classified_copy_for(path):
    """Return the classified copy beside *path* when it exists and is current."""
    try:
        text = os.fspath(path)
    except TypeError:
        return path
    if not isinstance(text, str) or not text:
        return path
    if os.path.splitext(text)[1].lower() not in ('.las', '.laz'):
        return path
    folder, name = os.path.split(os.path.abspath(text))
    if os.path.basename(folder).lower() == 'naksha_classified':
        return path
    candidate = os.path.join(folder, 'Naksha_Classified', name)
    if not os.path.isfile(candidate):
        return path
    try:
        if os.path.getmtime(candidate) + 0.001 < os.path.getmtime(text):
            return path
    except OSError:
        return path
    return candidate


def map_sources(source):
    if isinstance(source, (list, tuple)):
        return [classified_copy_for(item) for item in source]
    return classified_copy_for(source)


def _wrap(module, attribute, mapper):
    original = getattr(module, attribute, None)
    if not callable(original) or getattr(original, '_naksha_classified_hook', False):
        return
    if attribute == 'open_with_lnt':
        @functools.wraps(original)
        def wrapper(main_window, source, *args, **kwargs):
            return original(main_window, mapper(source), *args, **kwargs)
    else:
        @functools.wraps(original)
        def wrapper(app, sources, *args, **kwargs):
            return original(app, mapper(sources), *args, **kwargs)
    wrapper._naksha_classified_hook = True
    setattr(module, attribute, wrapper)
    _INSTALLED.append((module, attribute, original, wrapper))


def install():
    if _INSTALLED:
        return
    for module_name, attribute in (
            ('gui.lnt_open', 'open_with_lnt'),
            ('gui.native_cloud_sources', 'show_sources')):
        try:
            module = __import__(module_name, fromlist=[attribute])
            _wrap(module, attribute, map_sources)
        except Exception as exc:
            print(f'[Naksha] Classified-copy open hook skipped: {exc}')


def uninstall():
    while _INSTALLED:
        module, attribute, original, wrapper = _INSTALLED.pop()
        try:
            if getattr(module, attribute, None) is wrapper:
                setattr(module, attribute, original)
        except Exception as exc:
            print(f'[Naksha] Classified-copy open hook cleanup warning: {exc}')
