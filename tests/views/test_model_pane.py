"""ModelPane / ModelSection tests.

Phase 0 extracted a `ModelSection` helper. The pane's public API
(`set_gemini_models`, `set_hf_models`, `set_loading`, `set_hf_model_status`,
`set_caption_error`, and the four pyqtSignals) must remain unchanged so that
controllers don't need to be touched.
"""
from src.views.manual.model_pane import ModelPane
from src.views.manual.model_section import ModelSection


def test_pane_constructs(qapp):
    pane = ModelPane()
    assert isinstance(pane.gemini_section, ModelSection)
    assert isinstance(pane.hf_section, ModelSection)


def test_set_gemini_models(qapp):
    pane = ModelPane()
    pane.set_gemini_models(["a", "b", "c"])
    assert pane.gemini_section.model_combo.count() == 3
    assert pane.gemini_section.model_combo.itemText(0) == "a"


def test_set_hf_models(qapp):
    pane = ModelPane()
    pane.set_hf_models(["x"])
    assert pane.hf_section.model_combo.count() == 1


def test_set_gemini_prompts(qapp):
    pane = ModelPane()
    pane.set_gemini_prompts(["p1", "p2"])
    assert pane.gemini_section.prompt_combo.count() == 2


def test_set_loading_toggles_buttons(qapp):
    pane = ModelPane()
    pane.set_loading("gemini", True, 0, 0)
    assert pane.gemini_section.run_btn.isEnabled() is False
    assert pane.gemini_section.stop_btn.isEnabled() is True
    pane.set_loading("gemini", False)
    assert pane.gemini_section.run_btn.isEnabled() is True
    assert pane.gemini_section.stop_btn.isEnabled() is False


def test_set_loading_determinate_progress(qapp):
    pane = ModelPane()
    pane.set_loading("hf", True, 3, 10)
    assert pane.hf_section.progress.maximum() == 10
    assert pane.hf_section.progress.value() == 3


def test_set_hf_model_status_ok(qapp):
    pane = ModelPane()
    pane.set_hf_model_status("Loaded: x", is_loaded=True)
    assert "Loaded" in pane.hf_section.status_label.text()
    assert "green" in pane.hf_section.status_label.styleSheet()


def test_set_caption_error(qapp):
    pane = ModelPane()
    pane.set_caption_error("hf", "oops")
    assert pane.hf_section.status_label.text() == "oops"
    assert "red" in pane.hf_section.status_label.styleSheet()


def test_run_signal_relays(qapp, qtbot):
    pane = ModelPane()
    pane.set_gemini_models(["m1"])
    pane.set_gemini_prompts(["pmt"])

    received = []
    pane.gemini_run_signal.connect(lambda m, p: received.append((m, p)))

    pane.gemini_section.run_btn.click()
    assert received == [("m1", "pmt")]


def test_stop_signal_relays(qapp):
    pane = ModelPane()
    received = []
    pane.hf_stop_signal.connect(lambda: received.append(True))
    # The stop button is disabled until loading begins; enable it for the test.
    pane.hf_section.stop_btn.setEnabled(True)
    pane.hf_section.stop_btn.click()
    assert received == [True]


def test_status_label_is_selectable_and_wraps(qapp):
    """Long captioner error messages need to be copyable so users can
    paste them into bug reports, and they must word-wrap so they don't
    expand the captioning pane horizontally and crowd out the other
    panes."""
    from PyQt6.QtCore import Qt
    pane = ModelPane()
    for section in (pane.gemini_section, pane.hf_section):
        flags = section.status_label.textInteractionFlags()
        assert flags & Qt.TextInteractionFlag.TextSelectableByMouse, (
            f"{section!r}: status_label must be mouse-selectable"
        )
        assert section.status_label.wordWrap() is True, (
            f"{section!r}: status_label must word-wrap"
        )


def test_set_caption_error_routes_to_status_label(qapp):
    pane = ModelPane()
    pane.set_caption_error("gemini", "boom: 400 INVALID_ARGUMENT")
    assert "boom" in pane.gemini_section.status_label.text()
