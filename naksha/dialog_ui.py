"""Dialog layout and styling, scoped to Naksha."""
from pathlib import Path
from PySide6.QtCore import Qt, QSize
from PySide6.QtWidgets import (QHBoxLayout, QPushButton, QLabel, QTabBar, QFrame,
                               QVBoxLayout, QSizePolicy, QFormLayout, QAbstractSpinBox, QListView, QStyleFactory, QListWidget, QComboBox)

STYLE = """
QDialog#scanDialog {background:#f2f5f8;}
#scanDialog QCheckBox::indicator,#scanDialog QListWidget::indicator {
 width:16px;height:16px;image:url("@icons/box.svg");}
#scanDialog QCheckBox::indicator:checked,#scanDialog QListWidget::indicator:checked {image:url("@icons/tick.svg");}
#scanDialog QDoubleSpinBox::up-button,#scanDialog QDoubleSpinBox::down-button {
 width:20px; border-left:1px solid #d4e0e6;background:#eff5f7;}
#scanDialog QDoubleSpinBox::up-button:hover,#scanDialog QDoubleSpinBox::down-button:hover {background:#cdebe8;}
#scanDialog QDoubleSpinBox::up-arrow {image:url("@icons/up.svg");width:10px;height:6px;}
#scanDialog QDoubleSpinBox::down-arrow,#scanDialog QComboBox::down-arrow {image:url("@icons/down.svg");width:10px;height:6px;}
#scanDialog QComboBox::drop-down {border:none;width:24px;}
#scanDialog QComboBox QAbstractItemView {background:white;color:#183448;selection-background-color:#cef0eb;selection-color:#173444;}
#scanDialog QScrollBar:vertical {background:#f1f5f8;width:11px;margin:0px;}
#scanDialog QScrollBar::handle:vertical {background:#adc3d1;min-height:22px;border-radius:5px;}
#scanDialog QScrollBar::add-line:vertical,#scanDialog QScrollBar::sub-line:vertical {height:0px;}
#scanDialog QScrollBar::add-page:vertical,#scanDialog QScrollBar::sub-page:vertical {background:none;}
#scanDialog QWidget {color:#20384b; font-family:"Segoe UI";font-size:13px;}
#scanDialog QLabel {background:transparent;border:none;}
#scanDialog QLabel:disabled {color:#506579;}
#scanDialog QFrame#mast {background:#103647;border-radius:9px;}
#scanDialog QLabel#title {font-size:20px;font-weight:650;color:white;}
#scanDialog QLabel#source {color:#c9e3eb;}
#scanDialog QLabel#palette {color:#dbfff7;background:#205568;border-radius:5px;padding:6px 10px;}
#scanDialog QLabel#section {font-size:14px;font-weight:600;color:#173649;}
#scanDialog QLabel#count {color:#086858;font-weight:600;}
#scanDialog QGroupBox {background:white;border:1px solid #d6e0e7;border-radius:7px;margin-top:0px;padding-top:28px;font-weight:600;}
#scanDialog QGroupBox::title {subcontrol-origin:margin;subcontrol-position:top left;left:11px;top:8px;color:#164556;}
#scanDialog QScrollArea {border:none;background:white;}
#scanDialog QComboBox,#scanDialog QAbstractSpinBox,#scanDialog QLineEdit,#scanDialog QListWidget {
 background:white;color:#183448;border:1px solid #c4d2dd;border-radius:5px;padding:4px 7px;min-height:20px;
 selection-background-color:#d4f3ed;selection-color:#103e41;}
#scanDialog QListWidget {padding:3px;}
#scanDialog QListWidget::item {padding:3px 5px;border-radius:3px;}
#scanDialog QListWidget::item:hover {background:#eef7fa;}
#scanDialog QComboBox:focus,#scanDialog QAbstractSpinBox:focus,#scanDialog QLineEdit:focus,#scanDialog QListWidget:focus {border-color:#078474;}
#scanDialog QComboBox:disabled,#scanDialog QAbstractSpinBox:disabled {background:#eef2f5;color:#596c7d;}
#scanDialog QPushButton {padding:5px 12px;min-height:18px;border-radius:5px;background:white;border:1px solid #bdced9;color:#194658;font-weight:600;}
#scanDialog QPushButton:hover {background:#e4f5f2;border-color:#278a82;}
#scanDialog QPushButton:focus {border-color:#007c70;}
#scanDialog QPushButton:pressed {background:#cee9e7;}
#scanDialog QPushButton#primary {background:#00786b;color:white;border:1px solid #00786b;min-width:112px;padding:8px 16px;}
#scanDialog QPushButton#primary:hover {background:#006056;}
#scanDialog QPushButton:disabled,#scanDialog QPushButton#primary:disabled {background:#e1e8ed;color:#657888;border-color:#d7e1e8;}
#scanDialog QTabWidget::pane {border:0px;background:white;}
#scanDialog QTabBar::tab {background:#e2eaf0;padding:8px 4px;color:#365268;border-bottom:3px solid #ccd9e2;font-weight:600;}
#scanDialog QTabBar::tab:hover {background:#d6eceb;}
#scanDialog QTabBar::tab:selected {background:white;color:#00685c;border-bottom:3px solid #008c7d;}
#scanDialog QProgressBar {background:#dbe6ec;border:none;border-radius:3px;}
#scanDialog QProgressBar::chunk {background:#008879;border-radius:3px;}
"""


def header(dialog, main):
    mast = QFrame()
    mast.setObjectName('mast')
    row = QHBoxLayout(mast)
    row.setContentsMargins(16,10,16,10)
    stack = QVBoxLayout()
    stack.setSpacing(2)
    title = QLabel('Naksha')
    title.setObjectName('title')
    stack.addWidget(title)
    dialog.source_label = QLabel()
    dialog.source_label.setObjectName('source')
    dialog.source_label.setTextFormat(Qt.PlainText)
    dialog.source_label.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
    dialog.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    stack.addWidget(dialog.source_label)
    row.addLayout(stack,1)
    dialog.ptc_label = QLabel()
    dialog.ptc_label.setObjectName('palette')
    dialog.ptc_label.setTextFormat(Qt.PlainText)
    dialog.ptc_label.setMaximumWidth(340)
    row.addWidget(dialog.ptc_label)
    main.addWidget(mast)


def configure(d):
    d.setObjectName('scanDialog')
    d.run_button.setObjectName('primary')
    # Native Windows spin arrows and unchecked list indicators can disappear
    # behind the host stylesheet. Give these controls explicit Qt primitives.
    d._field_style = QStyleFactory.create('Fusion')
    if d._field_style:
        d._field_style.setParent(d)
        for cls in (QAbstractSpinBox,QListWidget,QComboBox):
            for widget in d.findChildren(cls):
                widget.setStyle(d._field_style)
    d.sources.setFlow(QListView.LeftToRight)
    d.sources.setWrapping(True)
    d.sources.setResizeMode(QListView.Adjust)
    d.sources.setGridSize(QSize(210,30))
    d.sources.setUniformItemSizes(False)
    d.sources.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    d.prj_list.setUniformItemSizes(True)
    d.setStyleSheet(STYLE.replace('@icons',Path(__file__).resolve().parent.as_posix()))
    d.low_mode.currentIndexChanged.connect(d._dependent_fields)
    d.below_iterative.toggled.connect(d._dependent_fields)
    d.w_limit_height.toggled.connect(d._dependent_fields)
    d.w_find_mode.currentIndexChanged.connect(d._dependent_fields)
    d._dependent_fields()
    d.bar.setTextVisible(False)
    d.bar.setFixedHeight(6)
    d.bar.setValue(0)
    d.bar.valueChanged.connect(lambda v: d.bar.setToolTip(f'{v}%'))
    d.status.setTextFormat(Qt.PlainText)
    d.status.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
    d.status.setMaximumHeight(56)
    d.tabs.setUsesScrollButtons(True)
    bar = d.tabs.tabBar()
    bar.setExpanding(True)

    bar.setElideMode(Qt.ElideNone)
    for i, check in enumerate(d.passes):
        title = d.tabs.tabText(i)
        check.setAccessibleName('Run '+title)
        check.setToolTip('Include '+title+' when you click Classify')
        check.setText('')
        check.setFixedSize(17,17)
        bar.setTabButton(i,QTabBar.LeftSide,check)
        bar.setTabToolTip(i,'Open '+title+' settings. Tick the box to run this pass.')
        check.clicked.connect(lambda on, i=i: d.tabs.setCurrentIndex(i) if on else None)
        check.toggled.connect(d._update_actions)
        box = d.tabs.widget(i).widget()
        box.setToolTip(box.title())
        box.setTitle(title+' settings')
        layout = box.layout()
        layout.setContentsMargins(14,7,14,12)
        layout.setVerticalSpacing(7)
        if isinstance(layout,QFormLayout):
            layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
    for b in d.findChildren(QPushButton):
        b.setAutoDefault(False)
    d.tabs.setCurrentIndex(4)
    d.sources.itemChanged.connect(d._update_actions)
    d.ground_class.currentIndexChanged.connect(d._update_actions)
    d.building_class.currentIndexChanged.connect(d._update_actions)
    d._update_actions()
