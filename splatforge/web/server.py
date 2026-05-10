"""
Web interface for SplatForge.

Provides a browser-based UI for point cloud visualization and editing
using a lightweight Flask server.
"""

import os
import json
import logging
import tempfile
import base64
from flask import Flask, render_template, request, jsonify, send_from_directory
from ..core.structures import SplatData
from ..core.io_handler import SplatIO
from ..core.editor import SplatEditor
from ..utils.helpers import format_number, format_bytes

logger = logging.getLogger(__name__)


def create_app(upload_folder: str = None) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        upload_folder: Directory for uploaded files (default: temp directory)

    Returns:
        Configured Flask app
    """
    app = Flask(__name__,
                template_folder=os.path.join(os.path.dirname(__file__), '..', 'templates'),
                static_folder=os.path.join(os.path.dirname(__file__), '..', 'static'))

    if upload_folder is None:
        upload_folder = os.path.join(tempfile.gettempdir(), 'splatforge_uploads')

    os.makedirs(upload_folder, exist_ok=True)
    app.config['UPLOAD_FOLDER'] = upload_folder
    app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max upload

    # Store current session data
    session_data = {'current': None, 'filepath': None}

    @app.route('/')
    def index():
        """Render the main page."""
        return render_template('index.html')

    @app.route('/api/info', methods=['GET'])
    def get_info():
        """Get current point cloud info."""
        if session_data['current'] is None:
            return jsonify({'loaded': False})

        data = session_data['current']
        stats = data.get_statistics()
        quality = SplatEditor.analyze_quality(data)

        return jsonify({
            'loaded': True,
            'num_splats': data.num_splats,
            'num_splats_formatted': format_number(data.num_splats),
            'source_file': data.source_file,
            'statistics': stats,
            'quality': quality,
            'bounding_box': {
                'min': data.bounding_box[0].tolist(),
                'max': data.bounding_box[1].tolist(),
            },
        })

    @app.route('/api/upload', methods=['POST'])
    def upload_file():
        """Handle file upload."""
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            data = SplatIO.auto_read(filepath)
            session_data['current'] = data
            session_data['filepath'] = filepath

            stats = data.get_statistics()
            return jsonify({
                'success': True,
                'filename': filename,
                'num_splats': data.num_splats,
                'statistics': stats,
            })
        except Exception as e:
            logger.error(f"Error loading file: {e}")
            return jsonify({'error': str(e)}), 500

    @app.route('/api/generate', methods=['POST'])
    def generate_sample():
        """Generate a sample point cloud."""
        params = request.get_json() or {}
        shape = params.get('shape', 'sphere')
        count = min(int(params.get('count', 5000)), 100000)

        try:
            from ..utils.helpers import create_sample_cloud
            data = create_sample_cloud(num_splats=count, shape=shape, seed=42)
            session_data['current'] = data

            return jsonify({
                'success': True,
                'shape': shape,
                'num_splats': data.num_splats,
            })
        except Exception as e:
            logger.error(f"Error generating sample: {e}")
            return jsonify({'error': str(e)}), 500

    @app.route('/api/filter/alpha', methods=['POST'])
    def filter_alpha():
        """Filter by alpha range."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        min_a = float(params.get('min', 0.0))
        max_a = float(params.get('max', 1.0))

        session_data['current'] = SplatEditor.filter_by_alpha(
            session_data['current'], min_a, max_a)
        return jsonify({'success': True, 'num_splats': session_data['current'].num_splats})

    @app.route('/api/filter/scale', methods=['POST'])
    def filter_scale():
        """Filter by scale range."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        min_s = float(params.get('min', 0.0))
        max_s = float(params.get('max', 100.0))

        session_data['current'] = SplatEditor.filter_by_scale(
            session_data['current'], min_s, max_s)
        return jsonify({'success': True, 'num_splats': session_data['current'].num_splats})

    @app.route('/api/filter/subsample', methods=['POST'])
    def subsample():
        """Randomly subsample."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        count = int(params.get('count', 1000))

        session_data['current'] = SplatEditor.random_subsample(
            session_data['current'], count, seed=42)
        return jsonify({'success': True, 'num_splats': session_data['current'].num_splats})

    @app.route('/api/transform/normalize', methods=['POST'])
    def normalize():
        """Normalize positions."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        mode = params.get('mode', 'center')

        session_data['current'] = SplatEditor.normalize_position(
            session_data['current'], mode)
        return jsonify({'success': True})

    @app.route('/api/transform/adjust_colors', methods=['POST'])
    def adjust_colors():
        """Adjust colors."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        brightness = float(params.get('brightness', 1.0))
        contrast = float(params.get('contrast', 1.0))
        saturation = float(params.get('saturation', 1.0))

        session_data['current'] = SplatEditor.adjust_colors(
            session_data['current'], brightness, contrast, saturation)
        return jsonify({'success': True})

    @app.route('/api/transform/adjust_scales', methods=['POST'])
    def adjust_scales():
        """Adjust scales."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        multiplier = float(params.get('multiplier', 1.0))

        session_data['current'] = SplatEditor.adjust_scales(
            session_data['current'], multiplier)
        return jsonify({'success': True})

    @app.route('/api/quality/analyze', methods=['GET'])
    def analyze_quality():
        """Analyze point cloud quality."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        quality = SplatEditor.analyze_quality(session_data['current'])
        return jsonify({'quality': quality})

    @app.route('/api/quality/repair', methods=['POST'])
    def auto_repair():
        """Auto-repair point cloud."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        repaired, repairs = SplatEditor.auto_repair(session_data['current'])
        session_data['current'] = repaired
        return jsonify({'success': True, 'repairs': repairs})

    @app.route('/api/export', methods=['POST'])
    def export_file():
        """Export current data to file."""
        if session_data['current'] is None:
            return jsonify({'error': 'No data loaded'}), 400

        params = request.get_json() or {}
        format_type = params.get('format', 'ply')
        filename = params.get('filename', 'output')

        try:
            if format_type == 'ply':
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{filename}.ply')
                SplatIO.write_ply(session_data['current'], filepath)
            elif format_type == 'splat':
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{filename}.splat')
                SplatIO.write_splat(session_data['current'], filepath)
            elif format_type == 'json':
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{filename}.json')
                SplatIO.write_json(session_data['current'], filepath)
            else:
                return jsonify({'error': f'Unsupported format: {format_type}'}), 400

            return jsonify({
                'success': True,
                'filepath': filepath,
                'filename': f'{filename}.{format_type}',
            })
        except Exception as e:
            logger.error(f"Export error: {e}")
            return jsonify({'error': str(e)}), 500

    @app.route('/api/visualization_data', methods=['GET'])
    def get_visualization_data():
        """Get point cloud data for 3D visualization (subsampled for performance)."""
        if session_data['current'] is None:
            return jsonify({'loaded': False})

        data = session_data['current']
        max_points = 50000  # Limit for browser rendering

        if data.num_splats > max_points:
            vis_data = SplatEditor.random_subsample(data, max_points, seed=0)
        else:
            vis_data = data

        return jsonify({
            'loaded': True,
            'num_splats': data.num_splats,
            'vis_splats': vis_data.num_splats,
            'positions': vis_data.positions.tolist(),
            'colors': vis_data.colors.tolist(),
            'scales': vis_data.scales.mean(axis=1).tolist(),
            'alphas': vis_data.alphas.flatten().tolist(),
        })

    @app.errorhandler(413)
    def request_entity_too_large(error):
        return jsonify({'error': 'File too large (max 500MB)'}), 413

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({'error': 'Internal server error'}), 500

    return app
