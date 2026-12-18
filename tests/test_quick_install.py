"""Unit tests for the Quick Install logic (no network, no GPU needed)."""

import re
import string
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import quick_install as qi  # noqa: E402

SMI_NEW_DRIVER = "| NVIDIA-SMI 621.24      KMD Version: 621.24      CUDA UMD Version: 13.5 |"
SMI_OLD_DRIVER = "| NVIDIA-SMI 551.61      Driver Version: 551.61      CUDA Version: 12.4     |"


def gpu(cap, cuda, name="Test GPU"):
    return qi.Gpu(name, cap, cuda)


class ParsingTests(unittest.TestCase):
    def test_cuda_version_new_driver_wording(self):
        self.assertEqual(qi.parse_cuda_version(SMI_NEW_DRIVER), (13, 5))

    def test_cuda_version_old_driver_wording(self):
        self.assertEqual(qi.parse_cuda_version(SMI_OLD_DRIVER), (12, 4))

    def test_cuda_version_missing(self):
        self.assertIsNone(qi.parse_cuda_version("NVIDIA-SMI has failed"))

    def test_gpu_rows_with_compute_capability(self):
        rows = qi.parse_gpu_rows("NVIDIA GeForce RTX 3070 Laptop GPU, 8.6\n")
        self.assertEqual(rows, [("NVIDIA GeForce RTX 3070 Laptop GPU", (8, 6))])

    def test_gpu_rows_without_compute_capability(self):
        self.assertEqual(qi.parse_gpu_rows("NVIDIA GeForce GTX 1060\n"), [("NVIDIA GeForce GTX 1060", None)])

    def test_gpu_rows_ignore_blank_lines_and_keep_all_cards(self):
        rows = qi.parse_gpu_rows("\nCard A, 6.1\n\nCard B, 8.9\n")
        self.assertEqual(rows, [("Card A", (6, 1)), ("Card B", (8, 9))])


class BuildChoiceTests(unittest.TestCase):
    def test_modern_card_on_new_driver_gets_cuda_128(self):
        choice = qi.pick_build(gpu((8, 6), (13, 5)))  # RTX 3070 on a current driver
        self.assertEqual((choice.tag, choice.reason), ("cu128", "modern"))

    def test_rtx_50_needs_cuda_128_and_a_new_enough_driver(self):
        self.assertEqual(qi.pick_build(gpu((12, 0), (12, 8))).tag, "cu128")
        too_old = qi.pick_build(gpu((12, 0), (12, 6)))
        self.assertEqual((too_old.tag, too_old.reason), ("cpu", "driver_old"))

    def test_modern_card_on_older_driver_gets_cuda_126(self):
        choice = qi.pick_build(gpu((7, 5), (12, 4)))  # RTX 2060 with a 2024 driver
        self.assertEqual((choice.tag, choice.reason), ("cu126", "driver_mid"))

    def test_pascal_gets_cuda_126_because_128_dropped_it(self):
        choice = qi.pick_build(gpu((6, 1), (13, 5)))  # GTX 1060
        self.assertEqual((choice.tag, choice.reason), ("cu126", "old_gpu"))

    def test_driver_older_than_cuda_12_falls_back_to_cpu(self):
        self.assertEqual(qi.pick_build(gpu((8, 6), (11, 8))).tag, "cpu")

    def test_unknown_driver_version_falls_back_to_cpu(self):
        self.assertEqual(qi.pick_build(gpu((8, 6), None)).tag, "cpu")

    def test_unknown_compute_capability_is_treated_as_modern(self):
        self.assertEqual(qi.pick_build(gpu(None, (13, 5))).tag, "cu128")

    def test_no_gpu_gets_cpu(self):
        choice = qi.pick_build(None)
        self.assertEqual((choice.tag, choice.reason), ("cpu", "no_gpu"))

    def test_nvidia_card_without_driver_is_explained(self):
        choice = qi.pick_build(None, nvidia_without_driver="NVIDIA GeForce GTX 1650")
        self.assertEqual((choice.tag, choice.reason, choice.detail), ("cpu", "no_driver", "NVIDIA GeForce GTX 1650"))

    def test_forced_build_wins(self):
        self.assertEqual(qi.pick_build(gpu((8, 6), (13, 5)), forced="cpu").tag, "cpu")
        self.assertEqual(qi.pick_build(None, forced="cu126").tag, "cu126")

    def test_every_choice_has_a_size_estimate(self):
        for tag in ("cu128", "cu126", "cpu"):
            self.assertIn(tag, qi.BUILDS)


class InstallDecisionTests(unittest.TestCase):
    def test_install_when_nothing_is_installed(self):
        self.assertTrue(qi.needs_torch_install(qi.Choice("cu128", "modern"), None))
        self.assertTrue(qi.needs_torch_install(qi.Choice("cpu", "no_gpu"), None))

    def test_cpu_choice_keeps_any_existing_torch(self):
        self.assertFalse(qi.needs_torch_install(qi.Choice("cpu", "no_gpu"), {"torch": "2.11.0+cpu", "cuda_build": None}))

    def test_cuda_choice_replaces_a_cpu_only_build(self):
        self.assertTrue(qi.needs_torch_install(qi.Choice("cu128", "modern"), {"torch": "2.11.0+cpu", "cuda_build": None}))

    def test_cuda_choice_keeps_an_existing_cuda_build(self):
        self.assertFalse(qi.needs_torch_install(qi.Choice("cu128", "modern"), {"torch": "2.11.0+cu128", "cuda_build": "12.8"}))


class CommandTests(unittest.TestCase):
    def test_torch_and_torchvision_come_from_the_same_pytorch_index(self):
        command = qi.torch_install_command("cu128")
        self.assertIn("torch", command)
        self.assertIn("torchvision", command)
        self.assertEqual(command[command.index("--index-url") + 1], "https://download.pytorch.org/whl/cu128")

    def test_never_mixes_in_pypi(self):
        # An extra index would let PyPI's newer CPU-only torch win over the CUDA wheels.
        self.assertNotIn("--extra-index-url", qi.torch_install_command("cu126"))


class MessageTests(unittest.TestCase):
    @staticmethod
    def placeholders(text):
        return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name is not None)

    def test_every_message_exists_in_both_languages_with_the_same_placeholders(self):
        for key, (turkish, english) in qi.MESSAGES.items():
            self.assertTrue(turkish.strip() and english.strip(), key)
            self.assertEqual(self.placeholders(turkish), self.placeholders(english), key)

    def test_every_build_reason_has_an_explanation(self):
        for reason in ("forced", "no_gpu", "no_driver", "driver_old", "old_gpu", "driver_mid"):
            self.assertIn(f"why_{reason}", qi.MESSAGES)

    def test_english_messages_contain_no_turkish_letters(self):
        for key, (_turkish, english) in qi.MESSAGES.items():
            self.assertIsNone(re.search("[çğıöşüÇĞİÖŞÜ]", english), key)


if __name__ == "__main__":
    unittest.main()
