import json
import importlib.util
import importlib
import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote, urlsplit
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('project_operations', ROOT / 'scripts/project.py')
OPERATIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OPERATIONS)


class ProjectStructureTests(unittest.TestCase):
    def test_every_root_python_module_is_in_the_code_map(self):
        mapping = (ROOT / 'docs/PROJECT_MAP.md').read_text(encoding='utf-8')
        files = [*ROOT.glob('*.py'), *(ROOT / 'tactisense').rglob('*.py')]
        for path in files:
            if path.name != '__init__.py':
                relative = path.relative_to(ROOT).as_posix()
                self.assertIn(f'](../{relative})', mapping, relative)

    def test_only_stable_launch_wrappers_remain_at_root(self):
        self.assertEqual({p.name for p in ROOT.glob('*.py')}, {'main.py', 'streamlit_app.py'})

    def test_review_template_and_launch_note_live_in_existing_purpose_folders(self):
        from tactisense.preprocessing.eeg_review import REVIEW_TEMPLATE
        self.assertEqual(REVIEW_TEMPLATE, ROOT / 'prototype/review_page.html')
        self.assertIn('__REVIEW_DATA__', REVIEW_TEMPLATE.read_text(encoding='utf-8'))
        self.assertTrue((ROOT / 'scripts/start_streamlit.txt').is_file())
        self.assertFalse((ROOT / 'review_page.html').exists())
        self.assertFalse((ROOT / 'start_streamlit.txt').exists())

    def test_every_package_module_imports_without_running_study_processing(self):
        for path in sorted((ROOT / 'tactisense').rglob('*.py')):
            if path.name == '__init__.py':
                continue
            module_name = '.'.join(path.relative_to(ROOT).with_suffix('').parts)
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertEqual(Path(module.__file__).resolve(), path.resolve())

    def test_package_imports_do_not_depend_on_removed_flat_modules(self):
        for path in (ROOT / 'tactisense').rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                names = ([node.module] if isinstance(node, ast.ImportFrom) else
                         [item.name for item in node.names] if isinstance(node, ast.Import) else [])
                for name in names:
                    if name:
                        self.assertFalse(name.startswith(('eeg_', 'prototype_', 'streamlit_')) or
                                         name == 'main', f'{path.name}: {name}')

    def test_shared_root_and_resource_defaults_survive_relocation(self):
        from tactisense.paths import ROOT as resource_root
        from tactisense.ingestion.questionnaires import ROOT as questionnaire_root
        from tactisense.app.prototype_app import STATIC
        from tactisense.ml.prototype_selected_model import DEFAULT_MODEL
        self.assertEqual(resource_root, ROOT)
        self.assertEqual(questionnaire_root, ROOT)
        self.assertEqual(STATIC, ROOT / 'prototype')
        self.assertTrue(DEFAULT_MODEL.is_relative_to(ROOT / 'data/derived'))

    def test_cli_help_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, str(ROOT / 'main.py'), '--help'],
                                    cwd=folder, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('serve-prototype', result.stdout)

    def test_diagnostic_module_entry_points_show_help_without_processing(self):
        for name in ('eeg_feasibility', 'eeg_ica_stability'):
            result = subprocess.run([sys.executable, '-m', f'tactisense.preprocessing.{name}', '--help'],
                                    cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--root', result.stdout)

    def test_new_public_documents_are_english_and_code_links_resolve(self):
        documents = [ROOT / 'README.md', *sorted((ROOT / 'docs').glob('*.md')),
                     *(ROOT / 'tactisense').rglob('*.md'), ROOT / 'scripts/project.py']
        local_only = {'data', 'Report', 'results', 'features', 'preprocessing', 'processed_eeg',
                      'IMPLEMENTATION_TRACKER.md', 'start_streamlit.txt'}
        for document in documents:
            text = document.read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'[\u4e00-\u9fff]', text), document.name)
            for href in re.findall(r'\]\(([^)]+)\)', text):
                parsed = urlsplit(href.strip('<>'))
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                target = (document.parent / unquote(parsed.path)).resolve()
                self.assertTrue(target.is_relative_to(ROOT), href)
                if target.relative_to(ROOT).parts and target.relative_to(ROOT).parts[0] in local_only:
                    continue  # Private data and local notes are absent in a source-only checkout.
                self.assertTrue(target.exists(), f'{document.name}: {href}')

    def helper(self, *args):
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run([sys.executable, str(ROOT / 'scripts/project.py'), *args], cwd=folder,
                                  capture_output=True, text=True, timeout=30)

    def test_helper_dry_run_resolves_paths_from_another_working_directory(self):
        expected = {
            'run': [['main.py', 'serve-prototype', '--port', '8502']],
            'test': [['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_eeg_features.py', '-v']],
            'check': [['main.py', '--help'], ['-m', 'pip', 'check']],
        }
        for action in expected:
            extra = ['--port', '8502'] if action == 'run' else ['--pattern', 'test_eeg_features.py'] if action == 'test' else []
            result = self.helper(action, *extra, '--dry-run')
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(Path(payload['working_directory']).resolve(), ROOT)
            self.assertEqual(Path(payload['interpreter']).resolve(), Path(sys.executable).resolve())
            self.assertEqual(payload['commands'], expected[action])
        result = self.helper('run', '--model', 'tests', '--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = json.loads(result.stdout)['commands'][0]
        self.assertEqual(command[-2], '--model')
        self.assertEqual(Path(command[-1]).resolve(), ROOT / 'tests')

    def test_helper_rejects_invalid_options_without_starting_a_server(self):
        for args in (('run', '--port', '0'), ('check', '--model', 'tests'),
                     ('run', '--pattern', 'test_*.py'), ('run', '--model', 'missing-model-folder')):
            with self.subTest(args=args):
                self.assertNotEqual(self.helper(*args, '--dry-run').returncode, 0)

    def test_helper_propagates_exit_status_and_never_uses_a_shell(self):
        with patch.object(OPERATIONS.subprocess, 'call', side_effect=[7]) as call:
            self.assertEqual(OPERATIONS.main(['check']), 7)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.kwargs, dict(cwd=ROOT))
        with patch.object(OPERATIONS.subprocess, 'call', side_effect=KeyboardInterrupt):
            self.assertEqual(OPERATIONS.main(['run']), 130)


if __name__ == '__main__':
    unittest.main()
