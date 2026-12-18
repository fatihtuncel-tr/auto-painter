"""The 'PyTorch is missing' messages: right text for the portable .exe vs. a source install, in both languages."""

import re
import sys
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import i18n  # noqa: E402
import runtime_info  # noqa: E402

TURKISH_LETTERS = re.compile("[çğıöşüÇĞİÖŞÜ]")
FEATURES = ("AI Ressam (GPU) modu", "Usta Ressam modu")


def portable(is_portable):
    return mock.patch.object(runtime_info, "is_portable_build", return_value=is_portable)


def quick_install_present(present):
    return mock.patch.object(runtime_info, "can_start_quick_install", return_value=present)


class StatusTextTests(unittest.TestCase):
    def test_portable_build_explains_that_it_has_no_pytorch(self):
        with portable(True):
            self.assertIn("Taşınabilir", runtime_info.torch_missing_status())
            self.assertNotIn("pip install", runtime_info.torch_missing_status())

    def test_source_install_points_to_quick_install(self):
        with portable(False), quick_install_present(True):
            self.assertIn("quick_install.bat", runtime_info.torch_missing_status())

    def test_other_platforms_keep_the_pip_hint(self):
        with portable(False), quick_install_present(False):
            self.assertIn("pip install torch", runtime_info.torch_missing_status())

    def test_detects_the_pyinstaller_exe(self):
        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertTrue(runtime_info.is_portable_build())
        with mock.patch.object(sys, "frozen", False, create=True):
            self.assertFalse(runtime_info.is_portable_build())

    def test_quick_install_is_never_started_from_the_exe(self):
        with portable(True):
            self.assertFalse(runtime_info.can_start_quick_install())


class DialogTextTests(unittest.TestCase):
    def variants(self):
        for is_portable, can_start in ((True, False), (False, True), (False, False)):
            for feature in FEATURES:
                with portable(is_portable), quick_install_present(can_start):
                    yield is_portable, can_start, feature, runtime_info.torch_missing_message(feature)

    def test_message_names_the_feature(self):
        for _p, _c, feature, message in self.variants():
            self.assertIn(feature, message)

    def test_portable_message_offers_the_guide_not_a_local_install(self):
        with portable(True):
            message = runtime_info.torch_missing_message(FEATURES[0])
        self.assertIn("taşınabilir sürüm", message)
        self.assertIn("tarayıcıda açılsın mı", message)

    def test_every_message_and_status_has_an_english_translation(self):
        texts = [message for *_rest, message in self.variants()]
        for is_portable, can_start in ((True, False), (False, True), (False, False)):
            with portable(is_portable), quick_install_present(can_start):
                texts.append(runtime_info.torch_missing_status())
        for text in texts:
            english = i18n._to_english(text)
            self.assertNotEqual(english, text)
            self.assertIsNone(TURKISH_LETTERS.search(english), english)

    def test_error_dialog_text_is_translated_too(self):
        for text in ("Hızlı Kurulum", "Hızlı Kurulum başlatılamadı. quick_install.bat dosyasına çift tıklayın."):
            self.assertIsNone(TURKISH_LETTERS.search(i18n._to_english(text)))


class OfferInstallTests(unittest.TestCase):
    """What happens when the user toggles an AI engine that needs PyTorch."""

    def test_portable_build_opens_the_guide_when_the_user_says_yes(self):
        with portable(True), mock.patch("tkinter.messagebox.askyesno", return_value=True) as ask, \
                mock.patch.object(runtime_info.webbrowser, "open") as browser:
            runtime_info.offer_torch_install(FEATURES[0])
        ask.assert_called_once()
        browser.assert_called_once_with(runtime_info.guide_url())

    def test_portable_build_does_nothing_when_the_user_says_no(self):
        with portable(True), mock.patch("tkinter.messagebox.askyesno", return_value=False), \
                mock.patch.object(runtime_info.webbrowser, "open") as browser:
            runtime_info.offer_torch_install(FEATURES[0])
        browser.assert_not_called()

    def test_source_install_starts_quick_install_on_yes(self):
        with portable(False), quick_install_present(True), mock.patch("tkinter.messagebox.askyesno", return_value=True), \
                mock.patch.object(runtime_info, "start_quick_install", return_value=True) as start:
            runtime_info.offer_torch_install(FEATURES[1])
        start.assert_called_once_with()

    def test_source_install_reports_a_launch_failure(self):
        with portable(False), quick_install_present(True), mock.patch("tkinter.messagebox.askyesno", return_value=True), \
                mock.patch.object(runtime_info, "start_quick_install", return_value=False), \
                mock.patch("tkinter.messagebox.showerror") as error:
            runtime_info.offer_torch_install(FEATURES[1])
        error.assert_called_once()

    def test_source_install_does_not_start_anything_on_no(self):
        with portable(False), quick_install_present(True), mock.patch("tkinter.messagebox.askyesno", return_value=False), \
                mock.patch.object(runtime_info, "start_quick_install") as start:
            runtime_info.offer_torch_install(FEATURES[1])
        start.assert_not_called()

    def test_other_platforms_just_show_a_warning(self):
        with portable(False), quick_install_present(False), mock.patch("tkinter.messagebox.showwarning") as warning:
            runtime_info.offer_torch_install(FEATURES[0])
        warning.assert_called_once()


class StartQuickInstallTests(unittest.TestCase):
    NEW_CONSOLE = 16

    def start(self, executable, popen):
        with mock.patch.object(sys, "executable", executable), mock.patch.object(runtime_info.subprocess, "Popen", popen), \
                mock.patch.object(runtime_info.subprocess, "CREATE_NEW_CONSOLE", self.NEW_CONSOLE, create=True):
            return runtime_info.start_quick_install()

    def test_runs_in_its_own_console_with_a_console_python(self):
        popen = mock.MagicMock()
        self.assertTrue(self.start(r"C:\Py\pythonw.exe", popen))
        command = popen.call_args.args[0]
        self.assertEqual(Path(command[0]).name.lower(), "python.exe")  # pythonw has no console to show progress in
        self.assertEqual(Path(command[1]).name, "quick_install.py")
        self.assertIn("--pause", command)  # keep the window open until the user has read the result
        self.assertIn("--no-shortcut", command)  # started from the app: no extra desktop shortcut
        self.assertEqual(popen.call_args.kwargs["creationflags"], self.NEW_CONSOLE)

    def test_reports_failure_when_the_process_cannot_start(self):
        self.assertFalse(self.start(r"C:\Py\python.exe", mock.MagicMock(side_effect=OSError)))


class GuideUrlTests(unittest.TestCase):
    def test_guide_follows_the_interface_language(self):
        with mock.patch.object(i18n, "current_language", return_value="tr"):
            self.assertIn("README.tr.md", runtime_info.guide_url())
        with mock.patch.object(i18n, "current_language", return_value="en"):
            self.assertNotIn("README.tr.md", runtime_info.guide_url())


if __name__ == "__main__":
    unittest.main()
