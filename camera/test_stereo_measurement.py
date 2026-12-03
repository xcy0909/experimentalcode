"""几何与统计的独立数值验证；合成测试不代表真实相机精度。"""
import csv
import tempfile
import unittest
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from measurement_ui import MeasurementUI
from stereo_measurement import MeasurementError, MeasurementSession, measure_length, summarize


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        # f=800 px, baseline=0.1 m, d=80 px -> Z=1 m；相差80 px -> 100 mm。
        self.q = np.array([[1, 0, 0, -100], [0, 1, 0, -60],
                           [0, 0, 0, 800], [0, 0, 10, 0]], dtype=float)
        self.disp = np.full((120, 240), 80, dtype=np.float32)
        self.image = np.zeros((120, 240, 3), dtype=np.uint8)
        self.points = [(100, 60), (180, 60)]

    def test_geometry_and_units(self):
        result = measure_length(self.disp, self.q, self.points)
        self.assertAlmostEqual(result['length_mm'], 100)
        self.assertAlmostEqual(result['endpoints'][0]['xyz_mm'][2], 1000)
        q_mm = self.q.copy()
        q_mm[3, 2] = 0.01
        self.assertAlmostEqual(measure_length(self.disp, q_mm, self.points, unit_to_mm=1)['length_mm'], 100)
        # 非等深端点仍应使用三维距离，不能只按像素长度乘固定比例。
        self.disp[59:62, 179:182] = 40
        result = measure_length(self.disp, self.q, self.points)
        xyz = cv2.reprojectImageTo3D(self.disp, self.q)
        expected = np.linalg.norm(xyz[60, 180] - xyz[60, 100]) * 1000
        self.assertAlmostEqual(result['length_mm'], float(expected), places=3)

    def test_rejects_invalid_points_and_sizes(self):
        for value in (0, float('nan'), float('inf'), -1):
            bad = self.disp.copy()
            bad[60, 100] = value
            with self.assertRaises(MeasurementError):
                measure_length(bad, self.q, self.points)
        with self.assertRaises(MeasurementError):
            measure_length(self.disp, self.q, self.points, expected_size=(640, 480))
        with self.assertRaises(MeasurementError):
            measure_length(self.disp.astype(np.int16), self.q, self.points)
        self.disp[59, 100] = 140
        with self.assertRaises(MeasurementError):
            measure_length(self.disp, self.q, self.points)

    def test_statistics(self):
        stats = summarize([99, 100, 101], 100, 1)
        self.assertAlmostEqual(stats['bias_mm'], 0)
        self.assertAlmostEqual(stats['mae_mm'], 2/3)
        self.assertAlmostEqual(stats['rmse_mm'], np.sqrt(2/3))
        self.assertAlmostEqual(stats['std_mm'], 1)
        self.assertAlmostEqual(stats['range_mm'], 2)
        self.assertEqual(stats['within_tolerance_pct'], 100)
        self.assertIsNone(summarize([100], 100, 1)['std_mm'])
        for truth in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                summarize([100], truth, 1)

    def test_session_evidence_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = MeasurementSession(tmp, 100, 'test <object>', metadata={'synthetic': True})
            first = measure_length(self.disp, self.q, self.points)
            session.record(first, 1, self.image, self.disp, q_matrix=self.q)
            with self.assertRaises(MeasurementError):
                session.record(first, 1, self.image, self.disp, q_matrix=self.q)
            second = measure_length(self.disp * (100/101), self.q, self.points)
            session.record(second, 2, self.image, self.disp * (100/101), q_matrix=self.q)
            with (Path(tmp) / 'measurements.csv').open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(float(rows[1]['error_mm']), 1, places=4)
            report = (Path(tmp) / 'report.html').read_text(encoding='utf-8')
            self.assertIn('test &lt;object&gt;', report)
            self.assertIn('合成测试数据', report)
            with np.load(Path(tmp) / 'sample_001_data.npz', allow_pickle=False) as evidence:
                np.testing.assert_array_equal(evidence['q_matrix'], self.q)
            self.assertTrue((Path(tmp) / 'error_curve.svg').is_file())

    def test_frozen_selection_and_batch_new_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = MeasurementSession(tmp, 100)
            ui = MeasurementUI(session, self.q, {})
            ui.evaluate(self.image, self.disp)
            ui.on_mouse(cv2.EVENT_LBUTTONDOWN, 340, 60, 0, None)
            self.assertEqual(ui.endpoints, [])
            self.assertFalse(ui.frozen)
            for u, v in self.points:
                ui.on_mouse(cv2.EVENT_LBUTTONDOWN, u, v, 0, None)
                self.assertTrue(ui.frozen)
            ui.evaluate(self.image, self.disp)
            self.assertAlmostEqual(ui.result['length_mm'], 100)
            ui.handle_key(ord('b'), 1, self.image, self.disp)
            ui.auto_record(1, self.image, self.disp)
            self.assertEqual(len(session.rows), 0)
            ui.auto_record(2, self.image, self.disp)
            self.assertEqual(len(session.rows), 1)
            ui.last_sample_time = -float('inf')
            ui.auto_record(2, self.image, self.disp)
            self.assertEqual(len(session.rows), 1)
            panel = ui.draw(self.image, self.image, 'disparity', 10, 10)
            self.assertEqual(panel.shape, (240, 480, 3))

    def test_offline_cli_matching_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left_dir, disp_dir = root / 'left', root / 'disp'
            left_dir.mkdir()
            disp_dir.mkdir()
            calib = root / 'calib.xml'
            fs = cv2.FileStorage(str(calib), cv2.FILE_STORAGE_WRITE)
            fs.write('Q', self.q)
            fs.write('image_width', 240)
            fs.write('image_height', 120)
            fs.release()
            for i, length in enumerate((99, 100, 101)):
                cv2.imwrite(str(left_dir / f'left_{i:03}.png'), self.image)
                np.save(disp_dir / f'{i:03}_disp.npy', self.disp * (100/length))
            command = [sys.executable, str(Path(__file__).parent / 'step7_measurement.py'),
                       '--left-dir', str(left_dir), '--disp-dir', str(disp_dir),
                       '--calib-file', str(calib), '--reference-mm', '100',
                       '--points', '100', '60', '180', '60', '--output-dir', str(root / 'out')]
            subprocess.run(command, check=True, capture_output=True)
            summary = json.loads(next((root / 'out').glob('*/session.json')).read_text(encoding='utf-8'))['summary']
            self.assertEqual(summary['n'], 3)
            self.assertAlmostEqual(summary['std_mm'], 1, places=4)


if __name__ == '__main__':
    unittest.main()
