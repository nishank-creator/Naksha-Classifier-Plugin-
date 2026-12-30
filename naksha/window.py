"""Compact Naksha controls with PTC class names and colors."""
import os
from threading import Event
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QSize
from PySide6.QtGui import QColor, QIcon, QPixmap, QPainter, QBrush, QPen
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGridLayout, QLabel, QComboBox, QListWidget, QListWidgetItem, QDoubleSpinBox,
    QPushButton, QProgressBar, QMessageBox, QCheckBox, QGroupBox, QTabWidget,
    QLineEdit, QFileDialog)
from .core import (BuildingParams, VegetationBand, VegetationParams,
                   LowPointsParams, BelowSurfaceParams, GroundParams,
                   ground_presets, RULE_NAMES, RULE_THRESHOLDS, classify_naksha)
from .wires_poles import WiresParams, PolesParams, load_pole_library
from .host import Session, PrjFileSession, prj_block_files


_SWATCH_CACHE = {}


def _color_tuple(value):
    """Convert a PTC color value to an RGB tuple, or return None."""
    if value is None:
        return None
    try:
        if isinstance(value, QColor):
            return (value.red(), value.green(), value.blue()) if value.isValid() else None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if ',' in text:
                parts = [p.strip() for p in text.split(',')[:3]]
                if len(parts) == 3:
                    channels = [float(p) for p in parts]
                    if max(channels) <= 1.0:
                        return tuple(int(round(c * 255.0)) for c in channels)
                    return tuple(max(0, min(255, int(round(c)))) for c in channels)
            color = QColor(text)
            return (color.red(), color.green(), color.blue()) if color.isValid() else None
        if isinstance(value, (tuple, list)) and len(value) >= 3:
            channels = [float(x) for x in value[:3]]
            if all(0.0 <= c <= 1.0 for c in channels) and any(0.0 < c < 1.0 for c in channels):
                return tuple(int(round(c * 255.0)) for c in channels)
            if all(0.0 <= c <= 1.0 for c in channels) and max(channels) == 1.0 and all(
                    float(x).is_integer() for x in value[:3]) and any(c in (0.0, 1.0) for c in channels):
                # A PTC tuple (0, 1, 0) can be an integer RGB triplet.  Only
                # treat clearly fractional values as 0..1 floats.
                return tuple(int(round(c)) for c in channels)
            return tuple(max(0, min(255, int(round(c)))) for c in channels)
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _swatch_icon(color, size=12):
    rgb = _color_tuple(color) or (128, 128, 128)
    key = (rgb, int(size))
    cached = _SWATCH_CACHE.get(key)
    if cached is not None:
        return cached
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QBrush(QColor(*rgb)))
    painter.setPen(QPen(QColor(60, 60, 60), 1))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 2, 2)
    painter.end()
    icon = QIcon(pixmap)
    _SWATCH_CACHE[key] = icon
    return icon


def _read_ptc_file(path):
    text_path = str(path or '').strip()
    if not text_path or not os.path.isfile(text_path):
        return {}
    try:
        from gui.ptc_table import parse_ptc_file
        palette, _ = parse_ptc_file(text_path)
        return palette if isinstance(palette, dict) else {}
    except Exception:
        pass
    # Small self-contained fallback for hosts that do not expose the parser.
    palette = {}
    try:
        with open(text_path, 'r', encoding='utf-8-sig', errors='replace') as handle:
            lines = [line.strip() for line in handle if line.strip()
                     and not line.lstrip().startswith(('#', ';', '//'))]
        for i in range(0, len(lines) - 1, 2):
            header, detail = lines[i].split('\t'), lines[i + 1].split('\t')
            if len(header) < 2 or len(detail) < 5:
                continue
            code = int(header[0])
            color = _color_tuple(detail[3]) or (128, 128, 128)
            palette[code] = {
                'description': header[1],
                'lvl': header[2] if len(header) > 2 else '',
                'draw': detail[1],
                'color': color,
                'show': detail[4] == '1',
            }
    except Exception:
        return {}
    return palette


def _merge_palette(target, source):
    if not isinstance(source, dict):
        return
    for raw_code, raw_info in source.items():
        try:
            code = int(raw_code)
        except (TypeError, ValueError):
            continue
        if not isinstance(raw_info, dict):
            continue
        entry = target.setdefault(code, {})
        for key in ('description', 'lvl', 'draw', 'name', 'label'):
            value = raw_info.get(key)
            if isinstance(value, str) and value.strip() and not str(entry.get(key, '')).strip():
                entry[key] = value.strip()
        color = _color_tuple(raw_info.get('color'))
        if color is not None and 'color' not in entry:
            entry['color'] = color


def _ptc_palette(app):
    """Read class names and colors from the loaded/applied PTC and live schema."""
    candidates = []
    chosen_path = ''
    active_path = getattr(app, 'active_ptc_path', None)
    active_schema = getattr(app, 'active_ptc_schema', None)
    display = (getattr(app, 'display_mode_dialog', None)
               or getattr(app, 'display_dialog', None))
    staged = (display is not None
              and getattr(display, '_ptc_staged_until_apply', False)
              and getattr(display, 'current_ptc_path', None))
    if active_path:
        chosen_path = str(active_path)
    elif display is not None and getattr(display, 'current_ptc_path', None):
        chosen_path = str(getattr(display, 'current_ptc_path', '') or '')
    if chosen_path:
        file_palette = _read_ptc_file(chosen_path)
        if file_palette:
            candidates.append(file_palette)
    if isinstance(active_schema, dict) and active_schema:
        candidates.append(active_schema)
    if display is not None:
        display_path = str(getattr(display, 'current_ptc_path', '') or '')
        if display_path and display_path != chosen_path:
            file_palette = _read_ptc_file(display_path)
            if file_palette:
                candidates.append(file_palette)
        view_palette = (getattr(display, 'view_palettes', {}) or {}).get(0)
        if isinstance(view_palette, dict) and view_palette:
            candidates.append(view_palette)
    view_palette = (getattr(app, 'view_palettes', {}) or {}).get(0)
    if isinstance(view_palette, dict) and view_palette:
        candidates.append(view_palette)
    app_palette = getattr(app, 'class_palette', None)
    if isinstance(app_palette, dict) and app_palette:
        candidates.append(app_palette)
    merged = {}
    for candidate in candidates:
        _merge_palette(merged, candidate)
    return merged, chosen_path


def _meaningful_name(value, code):
    text = str(value or '').strip()
    if not text:
        return False
    lowered = text.lower()
    return lowered not in {str(code), f'class {code}', f'code {code}', '-', 'none'}


def _class_name(code, info):
    for key in ('description', 'lvl', 'name', 'label'):
        value = info.get(key, '')
        if _meaningful_name(value, code):
            return str(value).strip()
    return f'Class {code}'


class Worker(QThread):
    progress = Signal(int, str)
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, session, options, parent):
        super().__init__(parent)
        self.session, self.options = session, options
        self.cancelled = Event()

    def check(self):
        if self.cancelled.is_set():
            raise InterruptedError('Cancelled; no classes changed.')

    def classify(self, session, emit):
        data = session.prepare(lambda p, text: (self.check(), emit(int(p * 0.20), text)))
        self.check()
        before = np.array(data['classification'], copy=True)
        options = dict(self.options)
        polygons = options.pop('polygons', None)
        options['scope_polygons'] = polygons
        options['group_values'] = data.get('group')
        if polygons is not None:
            from gui.native_by_class import inside_any_polygon
            writable = np.zeros(len(before), bool)
            for start in range(0, len(before), 250_000):
                self.check()
                stop = start + 250_000
                writable[start:stop] = inside_any_polygon(data['xyz'][start:stop, :2], polygons)
            options['writable'] = writable
        after, report = classify_naksha(
            data['xyz'], before, check_cancel=self.check,
            progress=lambda p, t: emit(int(20 + p * 0.75), t),
            return_number=data.get('return_number'),
            number_of_returns=data.get('number_of_returns'), **options)
        return before, after, report

    def run(self):
        try:
            if getattr(self.session, 'collection', False):
                self.result.emit(self.session.classify_collection(
                    self.classify, self.options.get('polygons'), self.check, self.progress.emit))
            elif isinstance(self.session, PrjFileSession):
                from .batch import run
                copies = run(self.paths, self.destinations, self.classify,
                             self.check, self.progress.emit)
                self.result.emit(dict(copies=copies))
            else:
                self.result.emit(self.classify(self.session, self.progress.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class NakshaDialog(QDialog):
    def __init__(self, app):
        super().__init__(app)
        self.app, self.worker, self.session = app, None, None
        self._unloading = False
        self._payload = self._error = None
        self._palette = {}
        self._palette_signature = None
        self._prj_blocks = []
        self._prj_pending = []
        self._prj_results = []
        self._prj_total = 0
        self._prj_done = 0
        self._run_scope = 'cloud'
        self._pole_library_path = ''
        self._pole_items = []
        self.setWindowTitle('Naksha')
        from . import dialog_ui
        self.setMinimumSize(760, 560)
        available = self.screen().availableGeometry()
        self.resize(min(1040, available.width()-32), min(790, available.height()-70))
        main = QVBoxLayout(self)
        main.setContentsMargins(14,12,14,12)
        main.setSpacing(9)
        dialog_ui.header(self, main)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)
        self.ground_class = QComboBox()
        self.building_class = QComboBox()
        for combo in (self.ground_class, self.building_class):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(16)
        self.scope = QComboBox()
        self.scope.addItem('Entire loaded cloud', 'cloud')
        self.scope.addItem('Selected fences', 'fences')
        self.scope.addItem('PRJ block files', 'prj')
        self.scope.setToolTip('Entire loaded cloud, selected fences, or selected files '
                              'inside the PRJ loaded in the PRJ Window.')
        self.scope.currentIndexChanged.connect(self._scope_changed)
        self._picker = None
        self._picked = None  # (cloud path, fence polygons) picked in the view
        self.pick_button = QPushButton('Pick in view (hover + click)')
        self.pick_button.setAutoDefault(False)
        self.pick_button.setVisible(False)
        self.pick_button.clicked.connect(self._pick_fences)
        self.run_low = QCheckBox('Low points')
        self.run_low.setChecked(False)
        self.run_below = QCheckBox('Below surface')
        self.run_below.setChecked(False)
        self.run_ground = QCheckBox('Ground')
        self.run_ground.setChecked(False)
        self.run_vegetation = QCheckBox('Vegetation')
        self.run_vegetation.setChecked(True)
        self.run_buildings = QCheckBox('Buildings')
        self.run_buildings.setChecked(True)
        self.run_wires = QCheckBox('Wires')
        self.run_wires.setChecked(False)
        self.run_poles = QCheckBox('Poles')
        self.run_poles.setChecked(False)
        self.passes = (self.run_low, self.run_below, self.run_ground, self.run_vegetation,
                       self.run_buildings, self.run_wires, self.run_poles)
        for col, (title, field) in enumerate((('Process area', self.scope),
                                               ('Ground class', self.ground_class),
                                               ('Building class', self.building_class))):
            label = QLabel(title)
            label.setObjectName('section')
            label.setBuddy(field)
            grid.addWidget(label,0,col)
            grid.addWidget(field,1,col)
            grid.setColumnStretch(col,1)
        grid.addWidget(self.pick_button, 2, 0)
        main.addLayout(grid)
        inputs = QHBoxLayout()
        source_box = QGroupBox('Source classes')
        source_layout = QVBoxLayout(source_box)
        source_layout.setContentsMargins(8,6,8,6)
        self.sources = QListWidget()
        self.sources.setMinimumHeight(72)
        self.sources.setMaximumHeight(108)
        source_layout.addWidget(self.sources)
        inputs.addWidget(source_box,1)
        self.source_box = source_box

        self.prj_box = QGroupBox('PRJ files')
        prj_layout = QVBoxLayout(self.prj_box)
        prj_layout.setContentsMargins(8, 6, 8, 6)
        prj_layout.setSpacing(4)
        self.prj_label = QLabel('Results go to Naksha_Classified. Original files stay unchanged.')
        self.prj_label.setWordWrap(True)
        self.prj_label.setEnabled(False)
        prj_row = QHBoxLayout()
        prj_row.setSpacing(6)
        self.prj_list = QListWidget()
        self.prj_list.setMinimumHeight(66)
        self.prj_list.setMaximumHeight(110)
        self.prj_list.setToolTip(
            'Block files of the PRJ loaded in the PRJ Window (or the files of the loaded '
            'point-cloud set). Tick the files to classify.')
        self.prj_list.itemChanged.connect(self._prj_selection_changed)
        self.prj_reload = QPushButton('Reload PRJ')
        self.prj_reload.clicked.connect(self.refresh_prj)
        prj_row.addWidget(self.prj_list, 1)
        actions = QVBoxLayout()
        self.prj_all = QPushButton('Select all')
        self.prj_clear = QPushButton('Clear')
        self.prj_all.clicked.connect(lambda: self._select_prj(Qt.Checked))
        self.prj_clear.clicked.connect(lambda: self._select_prj(Qt.Unchecked))
        for button in (self.prj_reload,self.prj_all,self.prj_clear):
            actions.addWidget(button)
        prj_row.addLayout(actions)
        prj_layout.addLayout(prj_row)
        self.prj_box.setVisible(False)
        prj_layout.addWidget(self.prj_label)
        inputs.addWidget(self.prj_box,2)
        main.addLayout(inputs)
        summary = QHBoxLayout()
        self.pass_count = QLabel()
        self.pass_count.setObjectName('count')
        summary.addWidget(self.pass_count)
        summary.addStretch()
        summary.addWidget(QLabel('Tick a box to run a pass. Click its name to edit settings.'))
        main.addLayout(summary)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        low_box = QGroupBox('Low Points')
        lform = QFormLayout(low_box)
        lform.setContentsMargins(10, 8, 10, 8)
        lform.setHorizontalSpacing(10)
        lform.setVerticalSpacing(6)
        self.low_to = QComboBox()
        self.low_to.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.low_to.setMinimumContentsLength(12)
        lform.addRow('To class', self.low_to)
        self.low_mode = QComboBox()
        self.low_mode.addItem('Groups (lowest tier)', 'groups')
        self.low_mode.addItem('Single points', 'single')
        lform.addRow('Search', self.low_mode)
        self.low_max_count = self.spin(1, 100000, 6, 1, 0)
        lform.addRow('Max count', self.low_max_count)
        self.low_more_than = self.spin(0.0, 1000.0, 0.50, 0.05, 2)
        lform.addRow('More than (m)', self.low_more_than)
        self.low_within = self.spin(0.01, 10000.0, 5.0, 0.5, 2)
        lform.addRow('Within (m)', self.low_within)
        self.low_all_context = QCheckBox('Use all classes as surrounding context')
        self.low_all_context.setChecked(True)
        lform.addRow('', self.low_all_context)
        self.low_below_ground = QCheckBox('Search below ground reference only')
        lform.addRow('', self.low_below_ground)
        low_hint = QLabel('Groups: search mode with max count 1 = single points, '
                          'more than 1 = lowest group tier.')
        low_hint.setEnabled(False)
        low_hint.setWordWrap(True)
        lform.addRow(low_hint)
        self.tabs.addTab(self._scrolled(low_box), 'Low Points')

        below_box = QGroupBox('Below Surface')
        bsform = QFormLayout(below_box)
        bsform.setContentsMargins(10, 8, 10, 8)
        bsform.setHorizontalSpacing(10)
        bsform.setVerticalSpacing(6)
        self.below_to = QComboBox()
        self.below_to.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.below_to.setMinimumContentsLength(12)
        bsform.addRow('To class', self.below_to)
        self.below_surface = QComboBox()
        self.below_surface.addItem('Planar', 'planar')
        self.below_surface.addItem('Curved', 'curved')
        bsform.addRow('Surface', self.below_surface)
        self.below_limit = self.spin(0.0, 1000.0, 4.0, 0.1, 2)
        bsform.addRow('Limit (x sigma)', self.below_limit)
        self.below_tol = self.spin(0.0, 100.0, 0.10, 0.01, 3)
        bsform.addRow('Z tolerance (m)', self.below_tol)
        self.below_neighbors = self.spin(3, 500, 25, 1, 0)
        bsform.addRow('Neighbors', self.below_neighbors)
        self.below_iterative = QCheckBox('Iterative pass')
        bsform.addRow('', self.below_iterative)
        self.below_max_iterations = self.spin(1, 100, 5, 1, 0)
        bsform.addRow('Max iterations', self.below_max_iterations)
        self.tabs.addTab(self._scrolled(below_box), 'Below Surface')

        ground_box = QGroupBox('Ground')
        gform = QFormLayout(ground_box)
        gform.setContentsMargins(10, 8, 10, 8)
        gform.setHorizontalSpacing(10)
        gform.setVerticalSpacing(6)
        self.ground_preset = QComboBox()
        for label, key in (
                ('Auto - Adaptive (Recommended)', 'adaptive'),
                ('Flat / Urban - 88° / 12° / 0.50 m', 'flat_urban'),
                ('Rolling Terrain - 55° / 15° / 0.80 m', 'rolling'),
                ('Hilly Terrain - 70° / 20° / 0.80 m', 'hilly'),
                ('Mountain / Steep - 80° / 25° / 1.20 m', 'mountain'),
                ('Standard - 60 m / 88° / 30° / 1.40 m', 'naksha_standard'),
                ('ENEL NT-298 macro - 60 m / 88° / 10° / 1.40 m', 'enel_nt298_macro'),
                ('Naksha macro - 2 m / 88° / 15° / 1.40 m', 'naksha_macro')):
            self.ground_preset.addItem(label, key)
        self.ground_preset.addItem('Custom (edit the values below)', 'custom')
        gform.addRow('Preset', self.ground_preset)
        self.ground_method = QComboBox()
        self.ground_method.addItem('Adaptive Auto-Tuned SGF (AA-SGF)', 'sgf')
        self.ground_method.addItem('Progressive TIN', 'progressive_tin')
        gform.addRow('Method', self.ground_method)
        self.sgf_terrain = QComboBox()
        self.sgf_terrain.addItem('Automatic (analyse the cloud)', 'automatic')
        self.sgf_terrain.addItem('Flat', 'flat')
        self.sgf_terrain.addItem('Urban', 'urban')
        self.sgf_terrain.addItem('Rolling', 'rolling')
        self.sgf_terrain.addItem('Mountainous', 'mountainous')
        self.sgf_terrain.addItem('Forest', 'forest')
        self.sgf_terrain.addItem('Mixed', 'mixed')
        self.sgf_terrain.setToolTip('Terrain selector. Automatic measures density, spacing, robust ground seeds, '
                                    'slope, roughness and elevation variation on a representative sample.')
        gform.addRow('Terrain', self.sgf_terrain)
        self.sgf_mode = QComboBox()
        self.sgf_mode.addItem('Fast', 'fast')
        self.sgf_mode.addItem('Balanced', 'balanced')
        self.sgf_mode.addItem('High accuracy', 'high_accuracy')
        self.sgf_mode.setToolTip('Fast/Balanced use more coarse cells on simple terrain; High accuracy '
                                 'refines more uncertain blocks and uses tighter tolerances.')
        gform.addRow('Processing mode', self.sgf_mode)
        self.sgf_hint = QLabel('AA-SGF keeps the SGF core and auto-tunes Da, cell size, max slope, '
                               'island size/height and an adaptive coarse-to-fine grid. No AI/ML.')
        self.sgf_hint.setEnabled(False)
        self.sgf_hint.setWordWrap(True)
        gform.addRow(self.sgf_hint)
        self.ground_seed = QComboBox()
        self.ground_seed.addItem('Aerial low + Ground points', 'aerial_low_ground')
        self.ground_seed.addItem('Lowest point per cell only', 'lowest_only')
        self.ground_seed.addItem('Current ground points only', 'ground_only')
        gform.addRow('Initial points', self.ground_seed)
        self.sgf_advanced = QCheckBox('Advanced Settings (manual SGF overrides)')
        gform.addRow('', self.sgf_advanced)
        self.sgf_advanced_box = QGroupBox('Advanced Settings')
        aform = QFormLayout(self.sgf_advanced_box)
        aform.setContentsMargins(8, 6, 8, 6)
        self.sgf_manual = QCheckBox('Fixed manual SGF (disable auto-tuning)')
        aform.addRow('', self.sgf_manual)
        self.sgf_accuracy = self.spin(0.05, 20.0, 0.5, 0.05, 2)
        self.sgf_override_accuracy = QCheckBox('Override')
        aform.addRow('SGF accuracy Da (m)', self._override_row(self.sgf_override_accuracy, self.sgf_accuracy))
        self.sgf_cell = self.spin(0.0, 50.0, 0.0, 0.5, 2)
        self.sgf_cell.setToolTip('Grid cell size; 0 = automatic from point density')
        self.sgf_override_cell = QCheckBox('Override')
        aform.addRow('SGF cell size (m, 0=auto)', self._override_row(self.sgf_override_cell, self.sgf_cell))
        self.sgf_coarse = self.spin(0.1, 50.0, 5.0, 0.5, 2)
        self.sgf_override_coarse_unit = QCheckBox('Override')
        aform.addRow('SGF coarse unit (m)', self._override_row(self.sgf_override_coarse_unit, self.sgf_coarse))
        self.sgf_slope = self.spin(1.0, 89.0, 45.0, 5.0, 1)
        self.sgf_override_max_slope = QCheckBox('Override')
        aform.addRow('SGF max slope (deg)', self._override_row(self.sgf_override_max_slope, self.sgf_slope))
        self.sgf_island_size = self.spin(1.0, 500.0, 60.0, 5.0, 1)
        self.sgf_override_island_size = QCheckBox('Override')
        aform.addRow('Roof/terrace island size (m)', self._override_row(self.sgf_override_island_size, self.sgf_island_size))
        self.sgf_island_height = self.spin(0.0, 100.0, 2.5, 0.5, 2)
        self.sgf_island_height.setToolTip('Raised islands smaller than the size above and higher than this '
                                          'above their surroundings are not ground. 0 = off.')
        self.sgf_override_island_height = QCheckBox('Override')
        aform.addRow('Island min height (m, 0=off)', self._override_row(self.sgf_override_island_height, self.sgf_island_height))
        self.sgf_override_rows = [
            (self.sgf_override_accuracy, self.sgf_accuracy),
            (self.sgf_override_cell, self.sgf_cell),
            (self.sgf_override_coarse_unit, self.sgf_coarse),
            (self.sgf_override_max_slope, self.sgf_slope),
            (self.sgf_override_island_size, self.sgf_island_size),
            (self.sgf_override_island_height, self.sgf_island_height),
        ]
        gform.addRow(self.sgf_advanced_box)
        self.ground_max_building = self.spin(0.1, 10000.0, 60.0, 1.0, 2)
        gform.addRow('Max building size (m)', self.ground_max_building)
        self.ground_terrain_angle = self.spin(0.0, 90.0, 88.0, 1.0, 1)
        gform.addRow('Terrain angle (deg)', self.ground_terrain_angle)
        self.ground_iteration_angle = self.spin(0.0, 90.0, 6.0, 0.5, 1)
        gform.addRow('Iteration angle (deg)', self.ground_iteration_angle)
        self.ground_iteration_distance = self.spin(0.0, 1000.0, 1.40, 0.05, 2)
        gform.addRow('Iteration distance (m)', self.ground_iteration_distance)
        self.ground_reduce_edge = QCheckBox('Reduce angle when edge is shorter than (m)')
        self.ground_reduce_edge.setChecked(True)
        gform.addRow('', self.ground_reduce_edge)
        self.ground_edge_length = self.spin(0.01, 1000.0, 5.0, 0.5, 2)
        gform.addRow('Edge length (m)', self.ground_edge_length)
        self.ground_stop = QCheckBox('Stop triangulation when edge is shorter than (m)')
        gform.addRow('', self.ground_stop)
        self.ground_stop_edge = self.spin(0.01, 1000.0, 2.0, 0.5, 2)
        gform.addRow('Stop edge (m)', self.ground_stop_edge)
        self.ground_upward = QCheckBox('Add only upward')
        gform.addRow('', self.ground_upward)
        self.ground_complete = QCheckBox('Complete ground from final TIN')
        self.ground_complete.setChecked(True)
        gform.addRow('', self.ground_complete)
        self.ground_gap_fill = self.spin(0.0, 2.0, 0.30, 0.01, 2)
        self.ground_gap_fill.setToolTip('Also classify points this close above the finished ground '
                                        'surface, removing unclassified specks. 0 = off. Larger values '
                                        'take more low vegetation.')
        gform.addRow('Fill gaps up to (m)', self.ground_gap_fill)
        self.fast_tin = QCheckBox('Reuse unchanged TIN triangles')
        self.fast_tin.setChecked(True)
        self.fast_tin.setToolTip('Reuse interpolation calculations without changing tile boundaries or insertion order.')
        gform.addRow('', self.fast_tin)
        ground_hint = QLabel('Terrain angle, iteration angle/distance, edge length and max building size apply to both methods. '
                             'Surface parameters are chosen automatically from the data.')
        ground_hint.setEnabled(False)
        ground_hint.setWordWrap(True)
        gform.addRow(ground_hint)
        from PySide6.QtWidgets import QScrollArea
        ground_scroll = QScrollArea()
        ground_scroll.setWidgetResizable(True)
        ground_scroll.setWidget(ground_box)
        self._ground_form = gform
        self._sgf_widgets = [self.sgf_terrain, self.sgf_mode, self.sgf_hint, self.sgf_advanced,
                             self.sgf_advanced_box]
        # Only the TIN-specific options are disabled for the default method; terrain angle,
        # iteration angle/distance, edge length, max building size and the preset keep
        # their usual meaning with both methods.
        self._tin_widgets = [self.ground_stop, self.ground_stop_edge, self.ground_complete, self.fast_tin]
        self.ground_method.currentIndexChanged.connect(self._ground_method_changed)
        self.ground_preset.currentIndexChanged.connect(self._ground_preset_changed)
        self.sgf_advanced.toggled.connect(self._sgf_advanced_changed)
        self.sgf_manual.toggled.connect(self._sgf_override_changed)
        # Default to the settings that leave the fewest holes in the ground.
        self.ground_preset.setCurrentIndex(self.ground_preset.findData('naksha_macro'))
        for cb, _ in self.sgf_override_rows:
            cb.toggled.connect(self._sgf_override_changed)
        self._ground_method_changed()
        self._sgf_advanced_changed()
        self.tabs.addTab(ground_scroll, 'Ground')

        veg_box = QGroupBox('Vegetation')
        veg_grid = QGridLayout(veg_box)
        veg_grid.setContentsMargins(8, 6, 8, 6)
        veg_grid.setHorizontalSpacing(6)
        veg_grid.setVerticalSpacing(4)
        veg_grid.addWidget(QLabel('Class'), 0, 1)
        min_head = QLabel('Min h (m)')
        max_head = QLabel('Max h (m)')
        min_head.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        max_head.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        veg_grid.addWidget(min_head, 0, 2)
        veg_grid.addWidget(max_head, 0, 3)
        self.veg_rows = []
        defaults = (
            ('Low', 'low_vegetation', 0.15, 0.50),
            ('Medium', 'medium_vegetation', 0.50, 3.00),
            ('High', 'high_vegetation', 3.00, 999.00),
        )
        for row, (label, semantic, default_min, default_max) in enumerate(defaults, start=1):
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(13)
            min_box = self.spin(-100.0, 1000.0, default_min, 0.05, 2)
            max_box = self.spin(-100.0, 10000.0, default_max, 0.1, 2)
            veg_grid.addWidget(QLabel(label), row, 0)
            veg_grid.addWidget(combo, row, 1)
            veg_grid.addWidget(min_box, row, 2)
            veg_grid.addWidget(max_box, row, 3)
            self.veg_rows.append((label, semantic, combo, min_box, max_box))
        self.v_max_tri = self.spin(0.01, 10000.0, 100.0, 1.0, 2)
        tri_row = QHBoxLayout()
        tri_row.setSpacing(6)
        tri_row.addWidget(QLabel('Max triangle (m)'))
        tri_row.addWidget(self.v_max_tri, 1)
        veg_grid.addLayout(tri_row, 4, 0, 1, 4)
        info = QLabel('Height = point Z − ground TIN Z (inclusive). Uses existing Ground points.')
        info.setEnabled(False)
        info.setWordWrap(True)
        veg_grid.addWidget(info, 5, 0, 1, 4)
        veg_grid.setColumnStretch(1, 1)
        self.tabs.addTab(self._scrolled(veg_box), 'Vegetation')

        building_box = QGroupBox('Buildings')
        bform = QFormLayout(building_box)
        bform.setContentsMargins(8, 6, 8, 6)
        bform.setHorizontalSpacing(8)
        bform.setVerticalSpacing(4)
        self.b_rule = QComboBox()
        for value, name in RULE_NAMES.items():
            self.b_rule.addItem(f'{value} — {name} ({RULE_THRESHOLDS[value]})', value)
        self.b_rule.setCurrentIndex(2)
        bform.addRow('Accept using', self.b_rule)
        self.b_area = self.spin(0.1, 1_000_000.0, 20.0, 1.0, 2)
        bform.addRow('Minimum size (m²)', self.b_area)
        self.b_tol = self.spin(0.001, 100.0, 0.20, 0.01, 3)
        bform.addRow('Z tolerance (m)', self.b_tol)
        self.b_slope = self.spin(0.1, 89.0, 70.0, 1.0, 1)
        bform.addRow('Max roof slope (deg)', self.b_slope)
        self.b_echo = QCheckBox('Use echo information')
        bform.addRow('', self.b_echo)
        self.tabs.addTab(self._scrolled(building_box), 'Buildings')

        wires_box = QGroupBox('Wires')
        wform = QFormLayout(wires_box)
        wform.setContentsMargins(10, 8, 10, 8)
        wform.setHorizontalSpacing(10)
        wform.setVerticalSpacing(6)
        self.wire_type = QComboBox()
        self.wire_type.addItem('Powerline wires (catenary)', 'powerline')
        self.wire_type.addItem('Generic straight wires', 'generic')
        wform.addRow('Type', self.wire_type)
        self.wire_to = QComboBox()
        self.wire_to.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.wire_to.setMinimumContentsLength(14)
        wform.addRow('To class', self.wire_to)
        self.wire_preset = QComboBox()
        self.wire_preset.addItem('Distribution (thin single wires)', (0.30, 0.10, 15.0))
        self.wire_preset.addItem('Transmission (large or bundled)', (1.50, 0.50, 4.0))
        self.wire_preset.addItem('Custom', None)
        wform.addRow('Line type', self.wire_preset)
        self.w_spacing = self.spin(0.01, 100.0, 0.30, 0.05, 2)
        wform.addRow('Wires apart (m)', self.w_spacing)
        self.w_tolerance = self.spin(0.001, 100.0, 0.10, 0.01, 3)
        wform.addRow('Tolerance from wire (m)', self.w_tolerance)
        self.w_min_length = self.spin(0.0, 10000.0, 5.0, 1.0, 2)
        wform.addRow('Min wire length (m)', self.w_min_length)
        self.w_max_angle = self.spin(0.0, 90.0, 90.0, 1.0, 1)
        wform.addRow('Max angle (deg)', self.w_max_angle)
        self.w_limit_height = QCheckBox('Limit result by height from ground')
        self.w_limit_height.setChecked(True)
        wform.addRow('', self.w_limit_height)
        self.w_min_distance = self.spin(0.0, 10000.0, 15.0, 1.0, 2)
        wform.addRow('Min distance from ground (m)', self.w_min_distance)
        preset_fields = (self.w_spacing, self.w_tolerance, self.w_min_distance)

        def apply_wire_preset(_index):
            values = self.wire_preset.currentData()
            if values is None:
                return
            for field, value in zip(preset_fields, values):
                field.blockSignals(True)
                field.setValue(value)
                field.blockSignals(False)

        def mark_wire_custom(_value):
            self.wire_preset.setCurrentIndex(self.wire_preset.count() - 1)

        self.wire_preset.currentIndexChanged.connect(apply_wire_preset)
        for field in preset_fields:
            field.valueChanged.connect(mark_wire_custom)
        self.w_find_mode = QComboBox()
        self.w_find_mode.addItem('All wires', 'all')
        self.w_find_mode.addItem('Parallel to alignment', 'parallel')
        self.w_find_mode.addItem('Perpendicular to alignment', 'perpendicular')
        wform.addRow('Find', self.w_find_mode)
        self.w_angle_tol = self.spin(0.0, 90.0, 4.0, 0.5, 1)
        wform.addRow('Angle tolerance (deg)', self.w_angle_tol)
        self.w_within = self.spin(0.0, 10000.0, 20.0, 1.0, 2)
        wform.addRow('Within offset (m)', self.w_within)
        wire_hint = QLabel('Parallel/Perpendicular uses the edges of the selected fence polygon as '
                           'alignment. Wires apart is the chain neighbour distance. Powerline fits '
                           'catenary segments; generic fits straight segments.')
        wire_hint.setEnabled(False)
        wire_hint.setWordWrap(True)
        wform.addRow(wire_hint)
        self.tabs.addTab(self._scrolled(wires_box), 'Wires')

        poles_box = QGroupBox('Poles')
        pform = QFormLayout(poles_box)
        pform.setContentsMargins(10, 8, 10, 8)
        pform.setHorizontalSpacing(10)
        pform.setVerticalSpacing(6)
        self.p_method = QComboBox()
        self.p_method.addItem('Automatic geometry (no library required)', 'geometry')
        self.p_method.addItem('Match pole library', 'library')
        self.pole_to = QComboBox()
        self.pole_wire = QComboBox()
        pform.addRow('Detection method', self.p_method)
        pform.addRow('Pole destination', self.pole_to)
        pform.addRow('Existing conductors', self.pole_wire)
        self.pole_wire.setToolTip('Optional wire class. When Wires runs, its destination is used automatically.')
        self.p_groups_with = QComboBox()
        self.p_groups_with.addItem('One or more points', 'one')
        self.p_groups_with.addItem('Majority of points', 'majority')
        self.p_groups_with.addItem('All points', 'all')
        pform.addRow('Groups with', self.p_groups_with)
        self.p_tolerance = self.spin(0.001, 100.0, 0.10, 0.01, 3)
        pform.addRow('Tolerance (m)', self.p_tolerance)
        self.p_rotation = QComboBox()
        self.p_rotation.addItem('Free', 'free')
        self.p_rotation.addItem('From selected vectors', 'vector')
        pform.addRow('Rotation', self.p_rotation)
        self.p_angle_tol = self.spin(0.0, 90.0, 4.0, 0.5, 1)
        pform.addRow('Angle tolerance (deg)', self.p_angle_tol)
        self.p_group_distance = self.spin(0.01, 100.0, 0.30, 0.05, 2)
        pform.addRow('Group distance (m)', self.p_group_distance)
        pole_lib_row = QHBoxLayout()
        pole_lib_row.setSpacing(6)
        self.pole_path = QLineEdit()
        self.pole_path.setPlaceholderText('OBJECT_LIBRARY.INF or its folder (pole library)')
        self.pole_browse = QPushButton('Browse INF...')
        self.pole_browse.clicked.connect(self._browse_pole_library)
        self.pole_reload = QPushButton('Reload')
        self.pole_reload.clicked.connect(self._reload_pole_library)
        self.pole_path.editingFinished.connect(self._reload_pole_library)
        pole_lib_row.addWidget(self.pole_path, 1)
        pole_lib_row.addWidget(self.pole_browse)
        pole_lib_row.addWidget(self.pole_reload)
        pform.addRow('Pole library', pole_lib_row)
        self.pole_items = QListWidget()
        self.pole_items.setMinimumHeight(60)
        self.pole_items.setMaximumHeight(100)
        pform.addRow('Items', self.pole_items)
        pole_hint = QLabel()
        pole_hint.setWordWrap(True)
        pform.addRow(pole_hint)

        def pole_mode(*_):
            library = self.p_method.currentData() == 'library'
            for field in (self.p_groups_with,self.p_rotation,self.p_angle_tol,
                          self.p_group_distance,pole_lib_row,self.pole_items):
                pform.setRowVisible(field,library)
            pform.setRowVisible(self.pole_to,not library)
            pform.setRowVisible(self.pole_wire,not library and not self.run_wires.isChecked())
            if library:
                pole_hint.setText('Choose OBJECT_LIBRARY.INF and its XYZ samples. Active items determine the output classes.')
            else:
                pole_hint.setText('Find continuous cylindrical shafts at least 3 m tall. '
                                  'Nearby conductors support detection. ' +
                                  ('Using the Wires destination.' if self.run_wires.isChecked()
                                   else 'Select a conductor class only if wires are already classified.'))
        self.p_method.currentIndexChanged.connect(pole_mode)
        self.run_wires.toggled.connect(pole_mode)
        pole_mode()
        self.tabs.addTab(self._scrolled(poles_box), 'Poles')
        main.addWidget(self.tabs, 1)

        self.status = QLabel('Apply a PTC in Display Mode, then choose the classes above.')
        self.status.setWordWrap(True)

        self.bar = QProgressBar()
        self.bar.setFixedHeight(14)
        main.addWidget(self.bar)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        buttons.addWidget(self.status,1)
        self.cancel_button = QPushButton('Cancel')
        self.run_button = QPushButton('Classify')
        self.run_button.setDefault(True)
        self.cancel_button.setEnabled(False)
        self.run_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.run_button)
        main.addLayout(buttons)

        self.controls = [self.ground_method, self.sgf_terrain, self.sgf_mode, self.sgf_advanced,
                         self.sgf_manual, self.ground_seed,
                         self.sgf_accuracy, self.sgf_cell, self.sgf_coarse, self.sgf_slope,
                         self.sgf_island_size, self.sgf_island_height,
                         self.sgf_override_accuracy, self.sgf_override_cell,
                         self.sgf_override_coarse_unit, self.sgf_override_max_slope,
                         self.sgf_override_island_size, self.sgf_override_island_height,
                         self.ground_class, self.building_class,
                         self.scope, self.run_low, self.run_below, self.run_ground,
                         self.run_vegetation, self.run_buildings,
                         self.run_wires, self.run_poles,
                         self.wire_type, self.wire_to, self.w_spacing, self.w_tolerance,
                         self.w_min_length, self.w_max_angle, self.w_limit_height,
                         self.w_min_distance, self.w_find_mode, self.w_angle_tol, self.w_within,
                         self.p_groups_with, self.p_tolerance, self.p_rotation,
                         self.p_angle_tol, self.p_group_distance, self.pole_path,
                         self.pole_browse, self.pole_reload, self.pole_items,
                         self.sources, self.v_max_tri, self.b_rule, self.b_area,
                         self.b_tol, self.b_slope, self.b_echo,
                         self.low_to, self.low_mode, self.low_max_count, self.low_more_than, self.low_within,
                         self.low_all_context, self.low_below_ground,
                         self.below_to, self.below_surface, self.below_limit, self.below_tol,
                         self.below_neighbors, self.below_iterative, self.below_max_iterations,
                         self.ground_preset, self.ground_max_building,
                         self.ground_terrain_angle, self.ground_iteration_angle,
                         self.ground_iteration_distance, self.ground_reduce_edge,
                         self.ground_edge_length, self.ground_stop, self.ground_stop_edge,
                         self.ground_upward, self.ground_complete, self.fast_tin,
                         self.ground_gap_fill,
                         self.prj_list, self.prj_reload]
        for _, _, combo, min_box, max_box in self.veg_rows:
            self.controls.extend([combo, min_box, max_box])
        self.controls.extend([self.prj_all,self.prj_clear,self.p_method,self.pole_to,self.pole_wire])
        self.controls.append(self.pick_button)
        self.refresh_classes()
        dialog_ui.configure(self)

    def _dependent_fields(self, *_):
        if self.worker is not None:
            return
        self.low_max_count.setEnabled(self.low_mode.currentData() == 'groups')
        self.below_max_iterations.setEnabled(self.below_iterative.isChecked())
        self.w_min_distance.setEnabled(self.w_limit_height.isChecked())
        alignment = self.w_find_mode.currentData() != 'all'
        self.w_angle_tol.setEnabled(alignment)
        self.w_within.setEnabled(alignment)

    def _select_prj(self, state):
        if self.worker is not None:
            return
        previous = self.prj_list.blockSignals(True)
        try:
            for i in range(len(self._prj_blocks)):
                self.prj_list.item(i).setCheckState(state)
        finally:
            self.prj_list.blockSignals(previous)
        self._update_source_label()

    def _update_actions(self, *_):
        if not hasattr(self, 'run_button'):
            return
        selected = [self.sources.item(i) for i in range(self.sources.count())
                    if self.sources.item(i).checkState() == Qt.Checked]
        excluded = (self.ground_class.currentData(), self.building_class.currentData())
        usable = sum(item.data(Qt.UserRole) not in excluded for item in selected)
        self.source_box.setTitle(f'Source classes   ·   {usable} selected')
        count = sum(c.isChecked() for c in self.passes)
        self.pass_count.setText(f'{count} of {len(self.passes)} passes enabled')
        prj = self.scope.currentData() == 'prj'
        n = len(self._selected_prj_blocks()) if prj else 0
        total = len(self._prj_blocks)
        self.prj_box.setTitle(f'PRJ files   ·   {n} of {total} selected')
        idle = self.worker is None
        self.prj_all.setEnabled(idle and prj and n < total)
        self.prj_clear.setEnabled(idle and n > 0)
        reason = ('Apply a PTC in Display Mode.' if not self._palette else
                  'Tick at least one classification pass.' if not count else
                  'Select a source other than Ground or Building.' if not usable else
                  'Select at least one PRJ block.' if prj and not n else '')
        self.run_button.setEnabled(idle and not reason)
        if idle and (self.status.text().startswith('Ready.') or self.status.text() == getattr(self,'_reason',None)):
            self.status.setText(reason or 'Ready. Review the checked passes and click Classify.')
        self._reason = reason
        self.run_button.setToolTip(reason or 'Run the checked passes')
        self.run_button.setText(f'Classify {n} file' + ('s' if n != 1 else '') if prj and n else 'Classify')

    @staticmethod
    def _override_row(check, spin):
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(check)
        row.addWidget(spin, 1)
        return row

    def _sgf_advanced_changed(self, *_):
        sgf = self.ground_method.currentData() == 'sgf'
        adv = bool(self.sgf_advanced.isChecked())
        self.sgf_advanced_box.setVisible(sgf and adv)
        self._sgf_override_changed()

    def _sgf_override_changed(self, *_):
        sgf = self.ground_method.currentData() == 'sgf'
        manual = bool(self.sgf_manual.isChecked())
        for cb, spin in self.sgf_override_rows:
            cb.setEnabled(sgf and not manual)
            spin.setEnabled(sgf and (manual or cb.isChecked()))

    def _ground_method_changed(self, *_):
        sgf = self.ground_method.currentData() == 'sgf'
        # Values stay automatic until the user ticks Advanced and overrides one.
        for w in self._sgf_widgets[:-1]:          # the Advanced box follows its tick box
            w.setVisible(sgf)
            label = self._ground_form.labelForField(w)
            if label is not None:
                label.setVisible(sgf)
        self._sgf_advanced_changed()
        self._ground_preset_changed()

    def _ground_preset_changed(self, *_):
        """A preset fills the ground fields and locks them; Custom unlocks them."""
        key = str(self.ground_preset.currentData())
        values = ground_presets().get(key)
        if values is not None and self.sender() is self.ground_preset:
            self.ground_max_building.setValue(values['max_building_size_m'])
            self.ground_terrain_angle.setValue(values['terrain_angle_deg'])
            self.ground_iteration_angle.setValue(values['iteration_angle_deg'])
            self.ground_iteration_distance.setValue(values['iteration_distance_m'])
            self.ground_reduce_edge.setChecked(bool(values['reduce_angle_edge']))
            self.ground_edge_length.setValue(values['edge_length_m'])
            self.ground_stop.setChecked(bool(values['stop_triangulation']))
            self.ground_stop_edge.setValue(values['stop_edge_length_m'])
        editable = key == 'custom'
        sgf = self.ground_method.currentData() == 'sgf'
        for w in (self.ground_max_building, self.ground_terrain_angle, self.ground_iteration_angle,
                  self.ground_iteration_distance, self.ground_reduce_edge, self.ground_edge_length):
            w.setEnabled(editable)
        for w in self._tin_widgets:
            w.setEnabled(not sgf and (editable or w in (self.ground_complete, self.fast_tin)))

    def _scrolled(self, widget):
        from PySide6.QtWidgets import QScrollArea, QFrame
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setWidget(widget)
        return area

    def _browse_pole_library(self):
        start = self.pole_path.text().strip() or ''
        path, _ = QFileDialog.getOpenFileName(
            self, 'Choose pole library OBJECT_LIBRARY.INF', start,
            'object library (OBJECT_LIBRARY.INF);;All files (*)')
        if path:
            self.pole_path.setText(path)
            self._reload_pole_library()

    def _reload_pole_library(self):
        path = self.pole_path.text().strip()
        self._pole_library_path = path
        self._pole_items = []
        if hasattr(self, 'pole_items'):
            self.pole_items.clear()
        if not path:
            return
        try:
            _inf, items = load_pole_library(path)
        except Exception as exc:
            if hasattr(self, 'pole_items'):
                self.pole_items.addItem('Pole library error: ' + str(exc))
            return
        self._pole_items = items
        if hasattr(self, 'pole_items'):
            for item in items:
                state = 'active' if item.active else 'inactive'
                text = (f"[{state}] {item.name or '(unnamed)'} "
                        f"to class {item.to_class}")
                if item.error:
                    text += ' - ' + item.error
                else:
                    text += f" ({len(item.sample)} sample points)"
                self.pole_items.addItem(text)

    @staticmethod
    def spin(low, high, value, step, decimals):
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setValue(value)
        box.setSingleStep(step)
        box.setDecimals(decimals)
        return box

    def _cloud_path(self):
        return getattr(getattr(self.app, '_lnt_main_view', None), 'lnt_path', None)

    def _picked_polygons(self):
        if self._picked and self._picked[0] == self._cloud_path():
            return self._picked[1]
        return None

    def _pick_fences(self, *_):
        try:
            from .fence_pick import FencePicker
            picker = FencePicker(self.app, self)
            picker.done.connect(self._fences_picked)
            self._picker = picker
            self.hide()
            picker.start()
        except Exception as exc:
            self._picker = None
            self.show()
            QMessageBox.warning(self, 'Naksha', str(exc))

    def _fences_picked(self, polygons):
        picker, self._picker = self._picker, None
        if picker is not None:
            picker.deleteLater()
        if polygons:
            self._picked = (self._cloud_path(), polygons)
        self._show_pick_count()
        if not self._unloading:
            self.show()
            self.raise_()

    def _show_pick_count(self):
        polygons = self._picked_polygons()
        self.pick_button.setText(f'{len(polygons)} fence(s) picked - pick again' if polygons
                                 else 'Pick in view (hover + click)')

    def _scope_changed(self, *_):
        scope = self.scope.currentData()
        self.pick_button.setVisible(scope == 'fences')
        if scope != 'fences':
            self._picked = None
        self._show_pick_count()
        prj = scope == 'prj'
        self.prj_box.setVisible(prj)
        idle = self.worker is None
        self.prj_list.setEnabled(prj and idle)
        self.prj_reload.setEnabled(prj and idle)
        if prj and idle:
            self.refresh_prj()
        else:
            self._update_source_label()

    def _prj_selection_changed(self, *_):
        self._update_source_label()

    def _selected_prj_blocks(self):
        return [block for index, block in enumerate(self._prj_blocks)
                if index < self.prj_list.count()
                and self.prj_list.item(index).checkState() == Qt.Checked]

    def _update_source_label(self):
        if getattr(self, 'source_label', None) is None:
            return
        self._update_actions()
        if self.scope.currentData() == 'prj':
            blocks = self._selected_prj_blocks()
            if blocks:
                names = ', '.join(os.path.basename(b['path']) for b in blocks[:4])
                more = ', ...' if len(blocks) > 4 else ''
                self.source_label.setText(
                    f'{len(blocks)} PRJ file(s) selected ({names}{more})')
                self.source_label.setToolTip('\n'.join(b['path'] for b in blocks))
            else:
                self.source_label.setText('Choose PRJ files below.')
                self.source_label.setToolTip('')
            return
        sources = getattr(self.app, '_lnt_source_paths', None) or []
        if len(sources) > 1:
            self.source_label.setText(f'Loaded collection ? {len(sources)} files')
            self.source_label.setToolTip('\n'.join(map(str, sources)))
            return
        src = getattr(self.app, '_lnt_source_path', None)
        if src:
            self.source_label.setText(f'Cloud · {os.path.basename(src)}')
            self.source_label.setToolTip(str(src))
        else:
            self.source_label.setText('Open a LAS or LAZ cloud, or choose PRJ block files.')
            self.source_label.setToolTip('')

    def refresh_prj(self):
        if self.worker is not None:
            return
        checked = set()
        for index, block in enumerate(self._prj_blocks):
            item = self.prj_list.item(index)
            if item is not None and item.checkState() == Qt.Checked:
                checked.add(block['path'])
        blocks = prj_block_files(self.app)
        self._prj_blocks = blocks
        self.prj_list.blockSignals(True)
        self.prj_list.clear()
        for block in blocks:
            item = QListWidgetItem(f"{block['label']}  -  {os.path.basename(block['path'])}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if block['path'] in checked else Qt.Unchecked)
            item.setToolTip(block['path'])
            self.prj_list.addItem(item)
        if not blocks:
            empty = QListWidgetItem(
                'No PRJ files found. Load a PRJ in the PRJ Window, then click Reload PRJ.')
            empty.setFlags(Qt.NoItemFlags)
            self.prj_list.addItem(empty)
        self.prj_list.blockSignals(False)
        self._update_source_label()

    def refresh_classes(self):
        if self.worker is not None:
            return
        self._update_source_label()
        raw_schema, ptc_path = _ptc_palette(self.app)
        schema = {int(c): dict(v) for c, v in raw_schema.items() if isinstance(v, dict)}
        signature = (ptc_path, tuple(
            (code, rule.get('description', ''), rule.get('lvl', ''),
             rule.get('name', ''), rule.get('color'))
            for code, rule in sorted(schema.items())))
        if signature == self._palette_signature:
            return
        self._palette_signature = signature
        self._palette = schema
        if ptc_path:
            self.ptc_label.setText(f'PTC: {os.path.basename(ptc_path)}  ({len(schema)} classes)')
            self.ptc_label.setToolTip(ptc_path)
        elif schema:
            self.ptc_label.setText(f'Loaded classes: {len(schema)}')
            self.ptc_label.setToolTip('No applied PTC path. Showing the loaded class table.')
        else:
            self.ptc_label.setText('No PTC loaded')
            self.ptc_label.setToolTip('')

        from gui.AI.common.ptc_semantics import resolve_semantic_mapping
        # Resolve each class separately so extended PTC numbers (>255) work.
        matches = {}
        for code, rule in schema.items():
            for semantic in resolve_semantic_mapping({1: rule}).mapping:
                matches.setdefault(semantic, []).append(code)
        mapping = {}
        for semantic, found in matches.items():
            # When more than one code matches, keep the lowest non-zero code.
            non_zero = [c for c in found if c != 0]
            mapping[semantic] = min(non_zero or found)
        if 'uncategorized' not in mapping and 0 in schema and 0 not in mapping.values():
            mapping['uncategorized'] = 0
        codes = sorted(schema)
        if 'ground' not in mapping:
            # Never default the Ground class to unclassified class 0.
            if 1 in schema and 1 not in mapping.values():
                mapping['ground'] = 1
            else:
                mapping['ground'] = next((c for c in codes if c != 0), None)
        if 'building' not in mapping:
            if 5 in schema and 5 not in mapping.values():
                mapping['building'] = 5
            else:
                mapping['building'] = next(
                    (c for c in codes if c not in mapping.values()), None)

        self.ground_class.clear()
        self.building_class.clear()
        self.low_to.clear()
        self.below_to.clear()
        self.wire_to.clear()
        self.pole_to.clear()
        self.pole_to.addItem('Choose pole class...',None)
        self.pole_wire.clear()
        self.pole_wire.addItem('None / not classified',None)
        self.sources.blockSignals(True)
        self.sources.clear()
        for _, _, combo, _, _ in self.veg_rows:
            combo.clear()
            combo.addItem('— skip —', None)
        for code, rule in sorted(schema.items()):
            name = _class_name(code, rule)
            label = f'{code} — {name}'
            color = rule.get('color', (128, 128, 128))
            rgb = _color_tuple(color) or (128, 128, 128)
            icon = _swatch_icon(rgb)
            tooltip = f'PTC class {code}: {name}\nRGB {rgb[0]}, {rgb[1]}, {rgb[2]}'
            for combo in (self.ground_class, self.building_class):
                combo.addItem(icon, label, code)
                combo.setItemData(combo.count() - 1, tooltip, Qt.ToolTipRole)
            for combo in (self.low_to, self.below_to, self.wire_to, self.pole_to, self.pole_wire):
                combo.addItem(icon, label, code)
                combo.setItemData(combo.count() - 1, tooltip, Qt.ToolTipRole)
            for _, _, combo, _, _ in self.veg_rows:
                combo.addItem(icon, label, code)
                combo.setItemData(combo.count() - 1, tooltip, Qt.ToolTipRole)

        # Default destination roles.
        ground_index = self.ground_class.findData(mapping.get('ground'))
        if ground_index < 0 and codes:
            ground_index = 0
        building_index = self.building_class.findData(mapping.get('building'))
        if building_index < 0 or building_index == ground_index:
            building_index = next(
                (i for i, c in enumerate(codes) if c != mapping.get('ground')), -1)
        if ground_index >= 0:
            self.ground_class.setCurrentIndex(ground_index)
        if building_index >= 0:
            self.building_class.setCurrentIndex(building_index)

        used_codes = {mapping.get('ground'), mapping.get('building')}
        chosen_veg = set()
        # Low Points / Below Surface go to the PTC low-point class by default (both go
        # in the same class); never silently default them to Ground/Building/unclassified.
        veg_taken = {mapping.get(sem) for _, sem, _, _, _ in self.veg_rows}
        low_code = mapping.get('low_point')
        if low_code is None or low_code in used_codes or low_code in veg_taken:
            low_code = next((c for c in codes if c not in used_codes and c not in veg_taken and c != 0), None)
        for combo in (self.low_to, self.below_to):
            idx = combo.findData(low_code) if low_code is not None else -1
            combo.setCurrentIndex(idx if idx >= 0 else -1)
        for _, semantic, combo, _, _ in self.veg_rows:
            code = mapping.get(semantic)
            if code is None or code in used_codes or code in chosen_veg:
                combo.setCurrentIndex(0)
            else:
                idx = combo.findData(code)
                combo.setCurrentIndex(idx if idx >= 0 else 0)
                if idx >= 0:
                    chosen_veg.add(code)
        wire_code = mapping.get('wire')
        wire_occupied = used_codes | chosen_veg | ({low_code} if low_code is not None else set())
        if wire_code is None or wire_code in wire_occupied:
            wire_code = next((c for c in codes if c not in wire_occupied and c != 0), None)
        wire_idx = self.wire_to.findData(wire_code) if wire_code is not None else -1
        self.wire_to.setCurrentIndex(wire_idx if wire_idx >= 0 else -1)
        pole_code = mapping.get('pole')
        if pole_code is not None and pole_code not in wire_occupied:
            self.pole_to.setCurrentIndex(self.pole_to.findData(pole_code))
        protected = used_codes | {
            mapping[s] for s in ('wire', 'pole', 'low_point', 'high_noise') if s in mapping}
        # Default searches every non-protected class. Vegetation classes stay
        # available to the building pass (the ENEL macro classifies buildings
        # from the High vegetation class). Vegetation pass excludes only its
        # own destination classes.
        default_sources = set(schema) - protected

        for code, rule in sorted(schema.items()):
            name = _class_name(code, rule)
            label = f'{code} — {name}'
            color = rule.get('color', (128, 128, 128))
            rgb = _color_tuple(color) or (128, 128, 128)
            icon = _swatch_icon(rgb)
            tooltip = f'PTC class {code}: {name}\nRGB {rgb[0]}, {rgb[1]}, {rgb[2]}'
            item = QListWidgetItem(icon, label)
            item.setSizeHint(QSize(204,28))
            item.setData(Qt.UserRole, code)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if code in default_sources else Qt.Unchecked)
            item.setToolTip(tooltip)
            self.sources.addItem(item)
        self.sources.blockSignals(False)

        self._update_source_label()
        self._update_actions()
        if not schema:
            self.status.setText('Load and Apply a PTC in Display Mode first.')
        else:
            self.status.setText(self._reason or 'Ready. Review the checked passes and click Classify.')

    def start(self):
        if self.worker is not None:
            return
        self.refresh_classes()
        try:
            ground = self.ground_class.currentData()
            building = self.building_class.currentData()
            if ground is None or building is None:
                raise ValueError('Choose Ground and Building classes from the applied PTC.')
            ground_name = self.ground_class.currentText().split(' — ', 1)[-1]
            if int(ground) == 0 and not _meaningful_name(ground_name, 0):
                raise ValueError(
                    'The Ground class is an unnamed class 0. Choose the real Ground class '
                    '(for example class 1) before classifying.')
            if not (self.run_low.isChecked() or self.run_below.isChecked() or
                    self.run_ground.isChecked() or self.run_vegetation.isChecked() or
                    self.run_buildings.isChecked() or self.run_wires.isChecked() or
                    self.run_poles.isChecked()):
                raise ValueError('Choose at least one classification pass.')
            bands = []
            for label, _, combo, min_box, max_box in self.veg_rows:
                code = combo.currentData()
                if code is None:
                    continue
                bands.append(VegetationBand(int(code), float(min_box.value()),
                                            float(max_box.value())))
            if self.run_vegetation.isChecked() and not bands:
                raise ValueError('Choose at least one vegetation class (Low, Medium or High).')
            destination_codes = [int(ground), int(building)] + [b.class_code for b in bands]
            extra = []
            if self.run_low.isChecked():
                lp_to = self.low_to.currentData()
                if lp_to is None:
                    raise ValueError('Choose a destination class for Low Points.')
                extra.append(int(lp_to))
            if self.run_below.isChecked():
                bs_to = self.below_to.currentData()
                if bs_to is None:
                    raise ValueError('Choose a destination class for Below Surface.')
                extra.append(int(bs_to))
            # Low Points and Below Surface may share one class (both are "low point"), but
            # neither may overwrite Ground, Building or a vegetation class.
            if len(set(destination_codes)) != len(destination_codes) or set(extra) & set(destination_codes):
                raise ValueError('Low Points / Below Surface destination must differ from the '
                                 'Ground, Building and vegetation classes.')
            wire_to = None
            wire_params = None
            if self.run_wires.isChecked():
                if self.wire_to.currentData() is None:
                    raise ValueError('Choose a destination class for Wires.')
                wire_to = int(self.wire_to.currentData())
                if wire_to in set(destination_codes) | set(extra):
                    raise ValueError('Wires destination must differ from the Ground, Building, '
                                     'vegetation, Low Points and Below Surface classes.')
                wire_params = WiresParams(
                    wire_type=str(self.wire_type.currentData()),
                    spacing_m=float(self.w_spacing.value()),
                    tolerance_m=float(self.w_tolerance.value()),
                    min_length_m=float(self.w_min_length.value()),
                    max_angle_deg=float(self.w_max_angle.value()),
                    limit_by_height=bool(self.w_limit_height.isChecked()),
                    min_distance_m=float(self.w_min_distance.value()),
                    find_mode=str(self.w_find_mode.currentData()),
                    angle_tolerance_deg=float(self.w_angle_tol.value()),
                    within_offset_m=float(self.w_within.value()),
                )
            pole_params = None
            pole_codes = set()
            if self.run_poles.isChecked():
                target = reference = None
                loaded_items = ()
                if self.p_method.currentData() == 'geometry':
                    target = self.pole_to.currentData()
                    reference = wire_to if wire_to is not None else self.pole_wire.currentData()
                    if target is None:
                        self.tabs.setCurrentIndex(self.passes.index(self.run_poles))
                        self.pole_to.setFocus()
                        raise ValueError('Choose a pole destination class on the Poles tab.')
                    pole_codes = {int(target)}
                    if reference is not None and reference in pole_codes | set(destination_codes) | set(extra):
                        raise ValueError('Choose a distinct conductor class or select None.')
                else:
                    library_path = self.pole_path.text().strip()
                    if not library_path:
                        raise ValueError('Choose a pole library (OBJECT_LIBRARY.INF or its folder) for Find Poles.')
                    _inf, loaded_items = load_pole_library(library_path)
                    self._pole_items = loaded_items
                    self._reload_pole_library()
                    active_items = [item for item in loaded_items if item.active]
                    if not active_items:
                        raise ValueError("No active pole library items. Use 'Scan options' first and define pole library items.")
                    for item in active_items:
                        if item.sample is None or len(np.asarray(item.sample)) == 0:
                            detail = item.error or 'sample file missing or empty'
                            raise ValueError(f"Pole library item '{item.name or '(unnamed)'}': {detail}")
                    pole_codes = {int(item.to_class) for item in active_items}
                occupied = set(destination_codes) | set(extra)
                if wire_to is not None:
                    occupied.add(wire_to)
                if pole_codes & occupied:
                    raise ValueError('Poles destination classes must differ from the Ground, Building, '
                                     'vegetation, Low Points, Below Surface and Wires classes.')
                pole_params = PolesParams(
                    groups_with=str(self.p_groups_with.currentData()),
                    tolerance_m=float(self.p_tolerance.value()),
                    rotation_mode=str(self.p_rotation.currentData()),
                    angle_tolerance_deg=float(self.p_angle_tol.value()),
                    group_distance_m=float(self.p_group_distance.value()),
                    items=tuple(loaded_items), to_class=target, wire_class=reference,
                )
            sources = [self.sources.item(i).data(Qt.UserRole) for i in range(self.sources.count())
                       if self.sources.item(i).checkState() == Qt.Checked]
            sources = [c for c in sources if c not in (ground, building)]
            if not sources:
                raise ValueError('Choose at least one source class to search.')
            vegetation_params = VegetationParams(
                max_triangle_m=self.v_max_tri.value(), bands=tuple(bands))
            building_params = BuildingParams(
                rule=int(self.b_rule.currentData()),
                min_area_m2=self.b_area.value(),
                z_tolerance_m=self.b_tol.value(),
                use_echo=self.b_echo.isChecked(),
                max_roof_slope_deg=self.b_slope.value(),
            )
            low_points_params = LowPointsParams(
                search_mode=str(self.low_mode.currentData()),
                max_count=int(self.low_max_count.value()),
                more_than_m=float(self.low_more_than.value()),
                within_m=float(self.low_within.value()),
                below_ground_reference=bool(self.low_below_ground.isChecked()),
                all_classes_as_context=bool(self.low_all_context.isChecked()),
            )
            below_surface_params = BelowSurfaceParams(
                surface_type=str(self.below_surface.currentData()),
                limit_m=float(self.below_limit.value()),
                z_tolerance_m=float(self.below_tol.value()),
                num_neighbors=int(self.below_neighbors.value()),
                iterative=bool(self.below_iterative.isChecked()),
                max_iterations=int(self.below_max_iterations.value()),
            )
            preset = str(self.ground_preset.currentData())
            ground_defaults = dict(ground_presets().get(preset, {}))
            ground_params = GroundParams(
                method=str(self.ground_method.currentData()),
                sgf_auto=not self.sgf_manual.isChecked(),
                sgf_terrain=str(self.sgf_terrain.currentData()),
                sgf_mode=str(self.sgf_mode.currentData()),
                sgf_accuracy_m=float(self.sgf_accuracy.value()),
                sgf_cell_m=float(self.sgf_cell.value()),
                sgf_coarse_unit_m=float(self.sgf_coarse.value()),
                sgf_max_slope_deg=float(self.sgf_slope.value()),
                sgf_island_size_m=float(self.sgf_island_size.value()),
                sgf_island_height_m=float(self.sgf_island_height.value()),
                sgf_override_accuracy=bool(self.sgf_override_accuracy.isChecked()),
                sgf_override_cell=bool(self.sgf_override_cell.isChecked()),
                sgf_override_coarse_unit=bool(self.sgf_override_coarse_unit.isChecked()),
                sgf_override_max_slope=bool(self.sgf_override_max_slope.isChecked()),
                sgf_override_island_size=bool(self.sgf_override_island_size.isChecked()),
                sgf_override_island_height=bool(self.sgf_override_island_height.isChecked()),
                seed_method=str(self.ground_seed.currentData()),
                max_building_size_m=float(self.ground_max_building.value()),
                terrain_angle_deg=float(self.ground_terrain_angle.value()),
                iteration_angle_deg=float(self.ground_iteration_angle.value()),
                iteration_distance_m=float(self.ground_iteration_distance.value()),
                reduce_angle_edge=bool(self.ground_reduce_edge.isChecked()),
                edge_length_m=float(self.ground_edge_length.value()),
                stop_triangulation=bool(self.ground_stop.isChecked()),
                stop_edge_length_m=float(self.ground_stop_edge.value()),
                add_only_upward=bool(self.ground_upward.isChecked()),
                adaptive_thresholds=bool(ground_defaults.get('adaptive_thresholds', False)),
                complete_ground_from_final_tin=bool(self.ground_complete.isChecked()),
                fast_tin=self.fast_tin.isChecked(),
                gap_fill_m=float(self.ground_gap_fill.value()),
            )
            scope = self.scope.currentData()
            polygons = None
            blocks = []
            if scope == 'fences':
                from gui.lnt_ai_scope import select_fences
                polygons = self._picked_polygons() or select_fences(self.app)
                if not polygons:
                    return
            elif scope == 'prj':
                self.refresh_prj()
                blocks = self._selected_prj_blocks()
                if not blocks:
                    raise ValueError('Tick at least one PRJ file to classify.')
            self.options = dict(
                ground=int(ground), building=int(building), sources=sources,
                vegetation_params=vegetation_params,
                building_params=building_params,
                classify_vegetation=self.run_vegetation.isChecked(),
                classify_buildings=self.run_buildings.isChecked(),
                classify_low_points=self.run_low.isChecked(),
                low_points_to=int(self.low_to.currentData()) if self.run_low.isChecked() else None,
                low_points_from=sources,
                low_points_params=low_points_params,
                classify_below_surface=self.run_below.isChecked(),
                below_surface_to=int(self.below_to.currentData()) if self.run_below.isChecked() else None,
                below_surface_from=sources,
                below_surface_params=below_surface_params,
                classify_ground=self.run_ground.isChecked(),
                ground_from=sources,
                ground_params=ground_params,
                classify_wires=self.run_wires.isChecked(),
                wires_to=wire_to,
                wires_from=sources,
                wires_params=wire_params,
                wires_ground=int(ground),
                classify_poles=self.run_poles.isChecked(),
                poles_from=sources,
                poles_params=pole_params,
                tower_to=self._tower_class(set(destination_codes) | set(extra) | {wire_to}),
                polygons=polygons)
            destinations = set()
            if self.run_buildings.isChecked():
                destinations.add(int(building))
            if self.run_vegetation.isChecked():
                destinations |= {int(b.class_code) for b in bands}
            if self.run_low.isChecked():
                destinations.add(int(self.low_to.currentData()))
            if self.run_below.isChecked():
                destinations.add(int(self.below_to.currentData()))
            if self.run_ground.isChecked():
                destinations.add(int(ground))
            if self.run_wires.isChecked():
                destinations.add(int(wire_to))
            if self.run_poles.isChecked():
                destinations |= pole_codes
            tower_to = self.options.get('tower_to')
            if tower_to is not None and (self.run_vegetation.isChecked() or
                                         self.run_wires.isChecked() or self.run_poles.isChecked()):
                destinations.add(int(tower_to))
            self._destinations = destinations
            self._run_scope = scope
            blocks = list(blocks)
            self._prj_pending = [block['path'] for block in blocks]
            self._prj_results = []
            self._prj_total = len(self._prj_pending)
            self._prj_done = 0
            if scope == 'prj':
                unsupported = sorted({int(c) for c in destinations if not 0 <= int(c) <= 255})
                if unsupported:
                    raise ValueError(
                        'PRJ copies store LAS classes 0..255. Choose destination classes in '
                        '0..255 (unsupported: ' + ', '.join(str(c) for c in unsupported) + ').')
                for path in self._prj_pending:
                    if os.path.splitext(path)[1].lower() not in ('.las', '.laz'):
                        raise ValueError('PRJ block files must be LAS or LAZ: ' + path)
                self.session = PrjFileSession(self.app, self._prj_pending.pop(0))
            else:
                self.session = Session(self.app)
                self.session.fences = polygons
            self._begin_worker(fresh=True)
        except Exception as exc:
            if self.session is not None:
                self.session.close()
                self.session = None
            QMessageBox.warning(self, 'Naksha', str(exc))

    def _tower_class(self, taken):
        """PTC class named as a transmission tower, or None (no new control)."""
        for code, rule in sorted((self._palette or {}).items()):
            name = _class_name(code, rule).lower()
            if (('tower' in name or 'pylon' in name) and code not in taken
                    and not any(word in name for word in ('water', 'cooling', 'control'))):
                return int(code)
        return None

    def _begin_worker(self, fresh=True):
        self._payload = self._error = None
        self.worker = Worker(self.session, self.options, self)
        if self._run_scope == 'prj':
            self.worker.paths = [self.session.source, *self._prj_pending]
            self.worker.destinations = tuple(self._destinations)
            self._prj_pending.clear()
        self.worker.progress.connect(self.update_progress)
        self.worker.result.connect(self.receive_result)
        self.worker.failed.connect(self.receive_error)
        self.worker.finished.connect(self.finish)
        self.app._ai_run_active = True
        if fresh:
            self.hide()
            self.setWindowModality(Qt.ApplicationModal)
            self.show()
            self.bar.setValue(0)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        for control in self.controls:
            control.setEnabled(False)
        self.tabs.setEnabled(False)
        self.worker.start()

    def update_progress(self, value, text):
        self.bar.setValue(value)
        self.status.setText(text)

    def _apply_progress(self, value, text):
        self.update_progress(int(value), text)

    def receive_result(self, payload):
        self._payload = payload

    def receive_error(self, error):
        self._error = error

    def finish(self):
        worker = self.worker
        if worker is None:
            return
        cancelled = failed = False
        try:
            if worker.cancelled.is_set() or self._unloading:
                cancelled = True
                self.status.setText(
                    'Cancelled; finished PRJ copies are kept.' if self._run_scope == 'prj'
                    else 'Cancelled; no classes changed.')
            elif self._error:
                failed = True
                self.status.setText(self._error)
            elif self._run_scope == 'prj' and self._payload is not None:
                copies = self._payload['copies']
                self._prj_results = [path for path, changed in copies]
                self.bar.setValue(100)
                total = sum(changed for path, changed in copies)
                self.status.setText(f'{len(copies)} PRJ files saved, {total:,} points classified. '
                                    + ' | '.join(self._prj_results))
            elif self._payload is not None and getattr(self.session, 'collection', False):
                changed = self.session.apply(None, None, self._destinations,
                    progress=lambda v, text: self.update_progress(90 + int(v*.1), text))
                count = self._payload['loaded_files']
                self.bar.setValue(100)
                self.status.setText(f'{count} loaded files processed, {changed:,} points changed. '
                                    + ('Use Undo to revert or Save to retain edits.' if changed else ''))
            elif self._payload is not None:
                before, after, report = self._payload
                from inspect import signature
                apply_fn = self.session.apply
                if 'progress' in signature(apply_fn).parameters:
                    changed = apply_fn(before, after, self._destinations,
                                       progress=self._apply_progress)
                else:
                    changed = apply_fn(before, after, self._destinations)
                if self._run_scope != 'prj' or self._prj_done + 1 >= self._prj_total:
                    self.bar.setValue(100)
                band_parts = ', '.join(
                    f'{_class_name(b["class_code"], self._palette.get(b["class_code"], {}))} '
                    f'{b["changed"]:,}'
                    for b in report.get('vegetation_bands', []) if b.get('changed'))
                detail = f'Vegetation: {report.get("vegetation_changed", 0):,}'
                if band_parts:
                    detail += f' ({band_parts})'
                backend = report.get('acceleration', '')
                prefix = f'[{backend}] ' if backend else ''
                parts = [f'{changed:,} points classified.']
                if report.get('low_points_changed'):
                    parts.append(f'low points: {report["low_points_changed"]:,};')
                if report.get('below_surface_changed'):
                    parts.append(f'below surface: {report["below_surface_changed"]:,};')
                if report.get('ground_changed'):
                    ground_info = report.get('ground') or {}
                    if ground_info.get('aa_sgf'):
                        plan = (f"AA-SGF {ground_info.get('terrain', '')}/{ground_info.get('mode', '')}, "
                                f"Da={ground_info.get('sgf_accuracy_m', 0):.2f} m, "
                                f"cell={ground_info.get('sgf_cell_m', 0):.2f} m")
                        parts.append(f'ground: {report["ground_changed"]:,} ({plan});')
                    else:
                        parts.append(f'ground: {report["ground_changed"]:,};')
                if report.get('classify_buildings') is not False or report.get('building_changed', 0):
                    parts.append(f'buildings: {report.get("building_changed", 0):,};')
                if report.get('wires_changed'):
                    parts.append(f'wires: {report["wires_changed"]:,};')
                if report.get('poles_changed'):
                    parts.append(f'poles: {report["poles_changed"]:,};')
                if report.get('spans_changed'):
                    parts.append(f'conductor spans: {report["spans"].get("spans", 0)} '
                                 f'(+{report["spans_changed"]:,} points);')
                if report.get('completion_changed'):
                    parts.append(f'roof completion: +{report["completion_changed"]:,};')
                if report.get('poles_recovered'):
                    parts.append(f'pole shafts recovered: +{report["poles_recovered"]:,};')
                if report.get('ground_protected'):
                    parts.append(f'terrain kept out of buildings: {report["ground_protected"]:,};')
                if report.get('roof_gaps_recovered'):
                    parts.append(f'roof gaps closed: +{report["roof_gaps_recovered"]:,};')
                if report.get('building_rejected'):
                    parts.append(f'false building points removed: {report["building_rejected"]:,};')
                towers = report.get('towers') or {}
                if towers.get('towers'):
                    parts.append(f'lattice towers: {towers["towers"]} ({towers["changed"]:,} points);')
                parts.append(detail + ';')
                parts.append(f'roof planes: {report.get("planes", 0)};')
                parts.append(f'ground points: {report.get("vegetation_ground_points") or report.get("ground_points", 0):,}.')
                parts.append('Use Undo to revert, Save to retain the result.')
                self.status.setText(prefix + ' '.join(parts))
        except Exception as exc:
            failed = True
            self.status.setText(str(exc))
        finally:
            self.app._ai_run_active = False
            session = self.session
            try:
                if session is not None:
                    session.close()
            except Exception as exc:
                print(f'[Naksha] Session cleanup failed: {exc}')
            worker.deleteLater()
            self._prj_pending = []
            self.session = self.worker = self._payload = None
            self._run_scope = 'cloud'
            self._prj_total = 0
            restore_visible = self.isVisible() and not self._unloading
            self.hide()
            self.setWindowModality(Qt.NonModal)
            self.run_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
            for control in self.controls:
                control.setEnabled(True)
            self._ground_method_changed()
            self._scope_changed()
            self.tabs.setEnabled(True)
            self._dependent_fields()
            if self._unloading:
                self.deleteLater()
            elif restore_visible:
                self.show()

    def cancel(self):
        if self.worker is not None:
            self.worker.cancelled.set()
            self.cancel_button.setEnabled(False)
            self.status.setText('Cancelling; waiting for the current read or geometry batch…')

    def reject(self):
        if self.worker is not None:
            self.cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.cancel()
            event.ignore()
        else:
            event.accept()

    def shutdown(self):
        self._unloading = True
        if self._picker is not None:
            self._picker.finish(False)
        if self.worker is not None:
            self.cancel()
            self.hide()
        else:
            self.close()
            self.deleteLater()
