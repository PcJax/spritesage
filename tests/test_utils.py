from types import SimpleNamespace

import pytest
from PySide6 import QtWidgets

from spritesage import inference
from spritesage import utils


@pytest.fixture(scope="session", autouse=True)
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_ensure_llm_configured_opens_settings_on_missing_config(monkeypatch):
    class DummyManager:
        def get_client(self):
            raise inference.MissingConfigurationException("missing config")

    calls = []
    monkeypatch.setattr(
        utils, "prompt_for_llm_settings", lambda parent, message: calls.append(message) or True
    )

    assert utils.ensure_llm_configured(None, DummyManager()) is False
    assert calls == ["missing config"]


def test_ensure_llm_configured_does_not_swallow_other_errors():
    class DummyManager:
        def get_client(self):
            raise RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        utils.ensure_llm_configured(None, DummyManager())


def test_ensure_llm_configured_accepts_configured_manager():
    class DummyManager:
        def get_client(self):
            return object()

    assert utils.ensure_llm_configured(None, DummyManager()) is True


def test_text_input_dialog_uses_shared_popup_style(qapp):
    dialog = utils.TextInputDialog(
        title="New Sprite",
        label_text="Enter sprite filename:",
        default_text="hero",
    )
    label = dialog.findChild(QtWidgets.QLabel)
    line_edit = dialog.lineEdit()

    assert dialog.objectName() == utils.POPUP_DIALOG_OBJECT_NAME
    assert dialog.textValue() == "hero"
    assert label is not None
    assert label.property("dialogTextPanel") is None
    assert "QDialog#SpriteSagePopupDialog QLineEdit" in dialog.styleSheet()
    line_edit.ensurePolished()
    assert line_edit.palette().color(line_edit.palette().ColorRole.Base).name().lower() == (
        utils.APP_PALETTE["editable_value_bg"].lower()
    )
    assert line_edit.palette().color(line_edit.palette().ColorRole.Text).name().lower() == (
        utils.APP_PALETTE["text_color"].lower()
    )


def test_call_with_busy_returns_none_result(qapp):
    calls = []

    def worker():
        calls.append("ran")
        return None

    assert utils.call_with_busy(None, worker, message="Working") is None
    assert calls == ["ran"]


def test_call_with_progress_returns_none_result(qapp):
    progress = []

    def worker(progress_callback=None):
        progress.append("ran")
        assert progress_callback is not None
        progress_callback(1, 1, "Done")
        return None

    assert utils.call_with_progress(None, worker, message="Working") is None
    assert progress == ["ran"]


class _FakeBackend:
    def __init__(self, available):
        self.available = available

    def is_available(self):
        return self.available


class _FakeTorch:
    def __init__(self, version, cuda=False, mps=None):
        self.__version__ = version
        self.cuda = _FakeBackend(cuda)
        self.backends = SimpleNamespace()
        if mps is not None:
            self.backends.mps = _FakeBackend(mps)


@pytest.mark.parametrize(
    ("fake_torch", "expected"),
    [
        (_FakeTorch("2.14.1", cuda=True, mps=True), "cuda"),
        (_FakeTorch("2.14.1", mps=True), "mps"),
        (_FakeTorch("2.14.1", mps=False), "cpu"),
        (_FakeTorch("1.13.1", mps=True), "cpu"),
        (_FakeTorch("1.13.1+cpu"), "cpu"),
        (_FakeTorch("unknown", mps=True), "cpu"),
    ],
)
def test_background_removal_device_prefers_cuda_then_supported_mps(fake_torch, expected):
    assert utils._background_removal_device_name(fake_torch) == expected


class _FakeParameter:
    def __init__(self, model):
        self.model = model

    @property
    def device(self):
        return SimpleNamespace(type=self.model.device)


class _FakeBen2:
    def __init__(self, device, fail_on=()):
        self.device = device
        self.fail_on = set(fail_on)
        self.calls = []

    def parameters(self):
        return iter([_FakeParameter(self)])

    def to(self, device):
        self.device = device
        return self

    def inference(self, images, refine_foreground=False):
        self.calls.append(self.device)
        if self.device in self.fail_on:
            raise NotImplementedError("operator missing")
        return [image.convert("RGBA") for image in images]


def test_background_removal_retries_on_cpu_when_metal_fails(monkeypatch):
    from PIL import Image

    model = _FakeBen2("mps", fail_on={"mps"})
    monkeypatch.setattr(utils, "_BACKGROUND_REMOVAL_MODEL", model)

    outputs = utils.remove_background_images([Image.new("RGB", (4, 4))])

    assert model.calls == ["mps", "cpu"]
    assert model.device == "cpu"
    assert outputs[0].mode == "RGBA"


def test_background_removal_errors_off_metal_are_not_hidden(monkeypatch):
    from PIL import Image

    model = _FakeBen2("cpu", fail_on={"cpu"})
    monkeypatch.setattr(utils, "_BACKGROUND_REMOVAL_MODEL", model)

    with pytest.raises(NotImplementedError):
        utils.remove_background_images([Image.new("RGB", (4, 4))])
    assert model.calls == ["cpu"]
