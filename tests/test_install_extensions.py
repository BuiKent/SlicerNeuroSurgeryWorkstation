"""Unit tests for cai_dat/install_extensions.py profile selection and extension catalog."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cai_dat"))

import install_extensions as ie  # noqa: E402


class InstallExtensionsProfileTests(unittest.TestCase):
    def test_default_profile_is_core(self):
        self.assertEqual(ie.resolve_profile(argv=[], env={}), "core")

    def test_cli_flags_override_env(self):
        self.assertEqual(ie.resolve_profile(argv=["--full"], env={"SLICER_INSTALL_PROFILE": "core"}), "full")
        self.assertEqual(ie.resolve_profile(argv=["--core"], env={"SLICER_INSTALL_PROFILE": "full"}), "core")

    def test_env_selects_full(self):
        self.assertEqual(ie.resolve_profile(argv=[], env={"SLICER_INSTALL_PROFILE": "full"}), "full")

    def test_core_is_a_clean_subset_of_full(self):
        core = ie.all_extension_names("core")
        full = ie.all_extension_names("full")
        self.assertEqual(len(core), len(set(core)), "duplicate names in CORE_EXTENSIONS")
        self.assertEqual(len(full), len(set(full)), "duplicate names in EXTENSION_GROUPS")
        self.assertLess(len(core), len(full))
        missing = [name for name in core if name not in full]
        self.assertEqual(missing, [], f"CORE_EXTENSIONS missing from EXTENSION_GROUPS: {missing}")


if __name__ == "__main__":
    unittest.main()
