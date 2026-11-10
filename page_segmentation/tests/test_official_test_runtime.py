from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from official_test_recognition import json_file


class WindowsStatusRetryTests(unittest.TestCase):
    def test_transient_windows_replace_lock_is_retried(self):
        with patch('official_test_recognition.write_json_once',side_effect=[PermissionError(5,'sharing lock'),PermissionError(5,'sharing lock'),None]) as write:
            with patch('official_test_recognition.time.sleep'):
                json_file(Path('status.json'),{'status':'RUNNING'})
        self.assertEqual(write.call_count,3)

    def test_non_permission_failures_are_not_hidden(self):
        with patch('official_test_recognition.write_json_once',side_effect=ValueError('bad payload')):
            with self.assertRaises(ValueError):json_file(Path('status.json'),{})


if __name__=='__main__':unittest.main()
