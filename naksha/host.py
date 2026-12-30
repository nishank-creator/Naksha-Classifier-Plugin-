"""GUI-thread ownership and native classification/Undo integration."""
import os
import numpy as np


def view_native_missing(view):
    return getattr(view, 'native', None) is None


class NoFencePoints(ValueError):
    """A file has no points inside the selected fences."""


class Session:
    def __init__(self, app):
        from gui.lnt_ai_bridge import LntAiBridge, active_bridge
        from gui.lnt_collection import is_collection
        self.app = app
        self.view = getattr(app, '_lnt_main_view', None)
        if self.view is None or getattr(self.view, 'native', None) is None:
            raise ValueError('Open a LAS/LAZ point cloud first.')
        if (getattr(app, '_ai_run_active', False) or active_bridge(app) is not None
                or getattr(app, '_ai_preparation_worker', None)):
            raise ValueError('Another classification is running. Finish it before Naksha.')
        self.path = self.view.lnt_path
        self.collection = is_collection(self.path)
        self.member = None
        self.pending = None
        self.fences = None  # set by the dialog for a Selected fences run
        self.source = getattr(app, '_lnt_source_path', None)
        if not self.collection and (not self.source or not os.path.isfile(self.source)
                or os.path.splitext(self.source)[1].lower() not in ('.las', '.laz')):
            raise ValueError('The original LAS/LAZ source of the loaded cloud is unavailable.')
        store = getattr(app, '_lnt_section_store', None)
        if store is not None and getattr(store, 'view', None) is self.view:
            store.flush()
        self.revision = getattr(app, 'classification_revision', 0)
        self.schema = {int(c): dict(r) for c, r in app.active_ptc_schema.items()}
        # A private bridge avoids replacing another feature's retained cache.
        self.bridge = LntAiBridge(app, self.view)
        self.dataset = None

    def classify_collection(self, classify, polygons, check, emit):
        """Read one source at a time. Stage only edits in global native coordinates."""
        from gui.lnt_ai_batch import collection_members
        check()
        emit(0, 'Checking loaded LAS/LAZ files and tile mappings')
        members = collection_members(self.path, polygons)
        total = sum(int(m['total']) for m in members) or 1
        done = 0
        edits = []
        for i, member in enumerate(members):
            check()
            self.source = member['source']
            # The host reads only the leaves at the fences plus nearby context;
            # Worker.classify clips writes to the fence itself.
            self.member = dict(member, polygons=polygons)
            size = int(member['total'])
            tag = f"{i+1}/{len(members)} {os.path.basename(self.source)}"
            def progress(value, text):
                emit(int((90*done + size*min(90, value*.9))/total), f"{tag} | {text}")
            try:
                if not size:
                    continue
                before, after, report = classify(self, progress)
                check()
                mask = before != after
                if mask.any():
                    nodes, local = self.bridge.identity(mask)
                    edits.append((nodes, local, self.bridge.on_disk[mask], after[mask]))
                del before, after, mask, report
            except NoFencePoints:
                continue
            except InterruptedError:
                raise
            except Exception as exc:
                raise RuntimeError(f"{tag}: {exc}") from exc
            finally:
                self.dataset = None
                self.bridge.discard_cache()
                self.member = None
                done += size
        check()
        if edits:
            self.pending = tuple(np.concatenate(column) for column in zip(*edits))
        return dict(loaded_files=len(members))

    def prepare(self, progress):
        if self.collection:
            self.dataset = self.bridge.prepare(self.source, progress, member=self.member,
                                               flush_store=False)
            return self._require_points()
        # Member reads stream LAS chunks instead of retaining a LasData object.
        from gui.lnt_class_counts import read_directory
        _, entries = read_directory(self.path)
        member = {'lnt': self.path, 'source': self.source,
                  'nodes': np.arange(len(entries), dtype=np.uint32)}
        if self.fences:
            member['polygons'] = self.fences
        self.dataset = self.bridge.prepare(self.source, progress, member=member,
                                           flush_store=False)
        return self._require_points()

    def _require_points(self):
        if self.dataset is None:
            raise NoFencePoints('No points lie inside the selected fences.')
        return self.dataset

    def apply(self, before, after, destinations, progress=None):
        app = self.app
        if (getattr(app, '_lnt_main_view', None) is not self.view
                or self.view.native is None or self.view.lnt_path != self.path
                or getattr(app, 'classification_revision', 0) != self.revision):
            raise ValueError('The loaded cloud or its classes changed during classification. Run Naksha again.')
        if getattr(app, 'active_ptc_schema', None) != self.schema:
            raise ValueError('The applied PTC changed during classification. Run Naksha again.')
        allowed = {int(c) for c in destinations}
        if self.collection:
            if self.pending is None:
                return 0
            node, local, old_slots, values = self.pending
            self.pending = None
        else:
            before, after = np.asarray(before), np.asarray(after)
            if before.shape != after.shape or before.shape != self.dataset['classification'].shape:
                raise ValueError('The classification result has a different point count.')
            changed = before != after
            if not changed.any():
                return 0
            node, local = self.bridge.identity(changed)
            rows = np.flatnonzero(changed)
            old_slots = self.bridge.on_disk[rows].copy()
            values = after[rows]
        if np.any(~np.isin(values, list(allowed))):
            raise ValueError('Rejected a result that writes to an unexpected destination class.')
        # Convert only the changed rows to native class slots, using the same
        # mapping as LntAiBridge.commit().
        from gui.class_slots import slot_for
        codes, inverse = np.unique(values, return_inverse=True)
        slots = []
        for code in codes.tolist():
            slot = slot_for(app, int(code), allocate=True)
            if slot is None:
                raise ValueError(f'Invalid AI class number: {code}')
            slots.append(slot)
        new_slots = np.asarray(slots, dtype=np.uint8)[inverse].reshape(values.shape)
        # Group by native node so each affected leaf tile is rebuilt once per
        # group.  Chunks stay bounded to keep GPU uploads small and let the
        # view render between chunks instead of saturating the GPU in one call.
        order = np.argsort(node, kind='stable')
        node_s = node[order]
        local_s = local[order]
        old_s = old_slots[order]
        new_s = new_slots[order]
        rows_s = None if self.collection else rows[order]
        m = len(node)
        # Larger batches for very large edits (fewer leaf rebuilds and GPU uploads);
        # presentation below is time-throttled so the view stays responsive.
        target = 65_536 if m < 1_000_000 else (262_144 if m < 10_000_000 else 524_288)
        bounds_nodes = np.concatenate(([0], np.flatnonzero(node_s[1:] != node_s[:-1]) + 1, [m]))
        chunks = []
        cur_start = cur_end = None
        for gi in range(len(bounds_nodes) - 1):
            gs, ge = int(bounds_nodes[gi]), int(bounds_nodes[gi + 1])
            if ge - gs > target:
                if cur_start is not None:
                    chunks.append((cur_start, cur_end))
                    cur_start = cur_end = None
                for s in range(gs, ge, target):
                    chunks.append((s, min(s + target, ge)))
            elif cur_start is None:
                cur_start, cur_end = gs, ge
            elif ge - cur_start <= target:
                cur_end = ge
            else:
                chunks.append((cur_start, cur_end))
                cur_start, cur_end = gs, ge
        if cur_start is not None:
            chunks.append((cur_start, cur_end))

        if not self.collection:
            self.bridge.begin(self.dataset)
            self.dataset['classification'] = after.copy()
        written = []
        try:
            from gui.lnt_ai_bridge import sync_store_rows
            from PySide6.QtWidgets import QApplication
            from PySide6.QtCore import QEventLoop
            native = self.view.native
            timer = getattr(self.view, '_timer', None)
            timer_active = bool(timer is not None and timer.isActive())
            import time as _time
            last_present = 0.0
            for ci, (s, e) in enumerate(chunks):
                if (getattr(app, '_lnt_main_view', None) is not self.view
                        or view_native_missing(self.view)):
                    raise RuntimeError('The loaded cloud closed while classes were being applied.')
                n_chunk = node_s[s:e]
                l_chunk = local_s[s:e]
                os_chunk = old_s[s:e]
                ns_chunk = new_s[s:e]
                if not native.set_classes(n_chunk, l_chunk, ns_chunk,
                                          old_classification=os_chunk):
                    raise RuntimeError(f'Could not write AI classes into the .lnt: {native.last_error}')
                written.append((n_chunk, l_chunk, os_chunk, ns_chunk))
                if not self.collection:
                    self.bridge.on_disk[rows_s[s:e]] = ns_chunk
                try:
                    sync_store_rows(app, self.view, n_chunk, l_chunk, ns_chunk)
                except Exception as exc:
                    print(f'[Naksha] Section sync skipped: {exc}')
                now = _time.perf_counter()
                if now - last_present >= 0.12 or ci == len(chunks) - 1:
                    last_present = now
                    try:
                        native.request_redraw()
                    except Exception:
                        pass
                    if progress is not None:
                        try:
                            progress(2 + int(96 * e / max(m, 1)),
                                     f'Applying classes: {e:,}/{m:,} points (tile batch {ci + 1}/{len(chunks)})')
                        except Exception:
                            pass
                    # Let the view timer draw the previous tile batches and keep the
                    # window responsive without forcing a blocking frame.
                    try:
                        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
                    except Exception:
                        pass
                    if not timer_active:
                        try:
                            native.frame(0.0)
                        except Exception:
                            pass
        except Exception:
            # Roll back every chunk already written, newest first, so a failed
            # apply cannot leave a half-written classification.
            for n_chunk, l_chunk, os_chunk, ns_chunk in reversed(written):
                try:
                    self.view.native.set_classes(n_chunk, l_chunk, os_chunk,
                                                 old_classification=ns_chunk)
                    from gui.lnt_ai_bridge import sync_store_rows as _sync
                    _sync(app, self.view, n_chunk, l_chunk, os_chunk)
                except Exception as exc:
                    print(f'[Naksha] Rollback warning: {exc}')
            if not self.collection:
                self.bridge.on_disk[rows] = old_slots
                self.dataset['classification'] = before.copy()
            try:
                self.view.native.request_redraw()
                from PySide6.QtWidgets import QApplication
                QApplication.processEvents()
            except Exception:
                pass
            raise
        finally:
            if not self.collection:
                self.bridge.end()
        # Final presentation: request a redraw; the view timer draws the last
        # batch without a forced synchronous GPU frame.
        try:
            self.view.native.request_redraw()
            timer = getattr(self.view, '_timer', None)
            if timer is None or not timer.isActive():
                self.view.native.frame(0.0)
        except Exception:
            pass
        step = dict(type='ai_classification', ai_mode='naksha', fence_mode=False,
            old_classes=old_slots, oldclasses=old_slots,
            new_classes=new_slots, newclasses=new_slots,
            lnt_node=node, lnt_local=local, lnt_path=self.path)
        stack = getattr(app, 'undo_stack', None)
        if stack is None:
            stack = getattr(app, 'undostack', None)
        if stack is not None:
            stack.append(step)
            from gui.native_history_routing import record_native_action
            record_native_action(app, 'classification')
        app.classification_revision = int(getattr(app, 'classification_revision', 0)) + 1
        for attr in ('redo_stack', 'redostack'):
            redo = getattr(app, attr, None)
            if redo is not None:
                redo.clear()
        # Presentation failures must not report a completed write as failed.
        try:
            from gui.memory_manager import trim_undo_stack
            trim_undo_stack(app)
            from gui.point_count_widget import refresh_point_statistics
            refresh_point_statistics(app)
        except Exception as exc:
            print(f'[Naksha] Statistics refresh skipped: {exc}')
        return int(m)

    def close(self):
        self.pending = None
        self.bridge.discard_cache()
        self.bridge.deleteLater()
        self.dataset = None


def prj_block_files(app):
    """Point files of the PRJ loaded in the PRJ Window: ``{'label', 'path'}`` each.

    Blocks whose LAS/LAZ was not found beside the PRJ are left out. When no PRJ
    Window is loaded, the files of the loaded point-cloud set are listed.
    """
    dialog = getattr(app, 'block_identifier_dialog', None)
    blocks = []
    seen = set()
    for block in getattr(dialog, 'prj_data', None) or []:
        if not isinstance(block, dict):
            continue
        path = block.get('las_path')
        if not path or not os.path.isfile(str(path)):
            continue
        key = os.path.normcase(os.path.abspath(str(path)))
        if key in seen:
            continue
        seen.add(key)
        blocks.append({
            'label': str(block.get('label') or os.path.splitext(os.path.basename(str(path)))[0]),
            'path': str(path),
        })
    if blocks:
        return blocks
    sources = list(getattr(app, '_lnt_source_paths', None) or [])
    try:
        from gui.lnt_collection import is_collection
        view = getattr(app, '_lnt_main_view', None)
        collection = bool(view is not None and getattr(view, 'lnt_path', None)
                          and is_collection(view.lnt_path))
    except Exception:
        collection = False
    if not sources or not (collection or len(sources) > 1):
        return []
    for path in sources:
        text = os.fspath(path) if path else ''
        if not text or not os.path.isfile(text):
            continue
        if os.path.splitext(text)[1].lower() not in ('.las', '.laz'):
            continue
        key = os.path.normcase(os.path.abspath(text))
        if key in seen:
            continue
        seen.add(key)
        blocks.append({'label': os.path.splitext(os.path.basename(text))[0], 'path': text})
    return blocks


class PrjFileSession:
    """One selected PRJ block file that is not the open view.

    The plugin reads the LAS/LAZ, runs the same classification and writes a
    classified copy in ``Naksha_Classified`` beside the block file. The
    block file itself is not changed.
    """

    def __init__(self, app, path):
        self.app = app
        self.source = str(path)
        self.path = self.source
        self.dataset = None
        self.output_path = None

    def prepare(self, progress):
        import laspy
        source = self.source
        if not os.path.isfile(source):
            raise ValueError(f'PRJ block file not found: {source}')
        name = os.path.basename(source)
        with laspy.open(source, mode='r') as reader:
            total = int(reader.header.point_count)
            dims = set(reader.header.point_format.dimension_names)
            has_returns = 'return_number' in dims and 'number_of_returns' in dims
            name_map = {str(n).lower(): str(n) for n in dims}
            group_name = next((name_map[k] for k in (
                'group', 'pointgroup', 'tsgroup', 'grp', 'objectgroup') if k in name_map),
                next((v for k, v in name_map.items() if k.endswith('group')), None))
            xyz = np.empty((total, 3), dtype=np.float64)
            classification = np.empty(total, dtype=np.uint8)
            return_number = np.empty(total, dtype=np.uint8) if has_returns else None
            number_of_returns = np.empty(total, dtype=np.uint8) if has_returns else None
            group = np.zeros(total, dtype=np.int64) if group_name else None
            pos = 0
            for points in reader.chunk_iterator(1_000_000):
                count = len(points)
                stop = pos + count
                xyz[pos:stop, 0] = points.x
                xyz[pos:stop, 1] = points.y
                xyz[pos:stop, 2] = points.z
                classification[pos:stop] = np.asarray(points.classification, dtype=np.uint8)
                if has_returns:
                    return_number[pos:stop] = np.asarray(points.return_number, dtype=np.uint8)
                    number_of_returns[pos:stop] = np.asarray(points.number_of_returns, dtype=np.uint8)
                if group_name is not None:
                    group[pos:stop] = np.asarray(points[group_name], dtype=np.int64)
                pos = stop
                progress(pos / max(total, 1), f'Reading {name}: {pos:,}/{total:,} points')
        if pos != total:
            raise ValueError(f'Read {pos:,} of {total:,} points from {source}')
        self.dataset = dict(
            xyz=xyz, classification=classification,
            return_number=return_number, number_of_returns=number_of_returns,
            group=group, _source_file_path=source, loaded_file=source)
        return self.dataset

    def apply(self, before, after, destinations, progress=None):
        before = np.asarray(before)
        after = np.asarray(after)
        if before.shape != after.shape or before.shape != self.dataset['classification'].shape:
            raise ValueError('The classification result has a different point count.')
        if after.size and (int(after.min()) < 0 or int(after.max()) > 255):
            raise ValueError('PRJ block copies store LAS classes in 0..255. '
                             'Choose PTC destination classes in 0..255 for PRJ mode.')
        changed = before != after
        allowed = {int(c) for c in destinations}
        if np.any(~np.isin(after[changed], list(allowed))):
            raise ValueError('Rejected a result that writes to an unexpected destination class.')
        source = self.source
        target = os.path.join(os.path.dirname(os.path.abspath(source)),
                              'Naksha_Classified', os.path.basename(source))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        base, ext = os.path.splitext(target)
        temporary = base + '.tmp' + ext
        try:
            self._write_copy(source, np.asarray(after, dtype=np.uint8), temporary, progress)
            os.replace(temporary, target)
        except Exception:
            try:
                if os.path.isfile(temporary):
                    os.remove(temporary)
            except OSError:
                pass
            raise
        self.output_path = target
        return int(changed.sum())

    @staticmethod
    def _extended_header(header):
        import laspy
        extended = header.copy()
        point_format_id = (6, 6, 7, 7, 9, 10)[int(header.point_format.id)]
        point_format = laspy.PointFormat(point_format_id)
        point_format.dimensions.extend(extended.point_format.extra_dimensions)
        extended.set_version_and_point_format(laspy.header.Version(1, 4), point_format)
        return extended

    @staticmethod
    def _promote_points(points, point_format):
        import laspy
        result = laspy.PackedPointRecord.from_point_record(points, point_format)
        for name in points.point_format.extra_dimension_names:
            result.array[name] = points.array[name]
        result['scan_angle'] = np.rint(np.asarray(points['scan_angle_rank']) / 0.006).astype(np.int16)
        return result

    def _write_copy(self, source, classes, target, progress=None):
        import laspy
        need_extended = bool(classes.size) and int(classes.max()) > 31
        start = 0
        total = len(classes)
        with laspy.open(source, mode='r') as reader:
            source_format = int(reader.header.point_format.id)
            header = (self._extended_header(reader.header)
                      if need_extended and source_format < 6 else reader.header.copy())
            with laspy.open(target, mode='w', header=header,
                            do_compress=target.lower().endswith('.laz')) as writer:
                for points in reader.chunk_iterator(1_000_000):
                    count = len(points)
                    if int(header.point_format.id) != source_format:
                        points = self._promote_points(points, header.point_format)
                    points.classification = classes[start:start + count]
                    writer.write_points(points)
                    start += count
                    if progress is not None:
                        progress(start / max(total, 1),
                                 f'Writing {os.path.basename(target)}: {start:,}/{total:,} points')
        if start != total:
            raise ValueError(f'Classified copy write mismatch: {start:,}/{total:,}')

    def close(self):
        self.dataset = None
