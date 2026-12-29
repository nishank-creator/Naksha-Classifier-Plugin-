"""Entry point loaded by Naksha's Plugin Manager."""


class NakshaPlugin:
    def on_load(self, app_window):
        self.app_window = app_window
        self.dialog = None
        from .runtime import verify_host_runtime
        verify_host_runtime()
        from .classified_load import install as install_classified_load
        install_classified_load()

    def get_ribbon_button(self):
        return dict(label='Naksha', emoji='⛰️', callback=self.open, toggleable=False)

    def open(self, *_):
        from .window import NakshaDialog
        if self.dialog is None:
            self.dialog = NakshaDialog(self.app_window)
        self.dialog.refresh_classes()
        self.dialog.refresh_prj()
        self.dialog.showNormal()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def on_unload(self):
        from .classified_load import uninstall as uninstall_classified_load
        uninstall_classified_load()
        if self.dialog is not None:
            self.dialog.shutdown()
            self.dialog = None
