#!/usr/bin/env python3
"""
SplatForge CLI - Command-line interface for 3D Gaussian Splat point cloud editing.

Usage:
    splatforge info <file>                    Show point cloud information
    splatforge convert <input> <output>       Convert between formats (ply/splat/json)
    splatforge stats <file>                   Show detailed statistics
    splatforge quality <file>                 Analyze point cloud quality
    splatforge repair <input> <output>        Auto-repair and save
    splatforge filter <input> <output> [opts] Filter point cloud
    splatforge sample <output> [opts]         Generate sample point cloud
    splatforge web [port]                     Start web interface
"""

import argparse
import sys
import os
import json
import logging

# Add parent directory to path for direct execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splatforge.core.structures import SplatData
from splatforge.core.io_handler import SplatIO
from splatforge.core.editor import SplatEditor
from splatforge.utils.helpers import (
    format_number, format_bytes, estimate_memory, Timer, create_sample_cloud
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('splatforge')


def cmd_info(args):
    """Display basic point cloud information."""
    with Timer("Loading"):
        data = SplatIO.auto_read(args.input)

    print(f"\n{'='*60}")
    print(f"  SplatForge - Point Cloud Information")
    print(f"{'='*60}")
    print(f"  File:          {args.input}")
    print(f"  Splats:        {format_number(data.num_splats)}")
    print(f"  Bounding Box:  {data.bounding_box[0]} ~ {data.bounding_box[1]}")
    print(f"  Center:        {data.center}")
    print(f"  Extent:        {data.extent}")

    mem = estimate_memory(data.num_splats)
    print(f"  Memory Usage:  {format_bytes(mem['total'])}")
    print(f"{'='*60}\n")


def cmd_convert(args):
    """Convert between point cloud formats."""
    with Timer("Loading"):
        data = SplatIO.auto_read(args.input)

    ext = os.path.splitext(args.output)[1].lower()
    with Timer("Writing"):
        SplatIO.auto_write(data, args.output)

    print(f"Converted {format_number(data.num_splats)} splats: {args.input} -> {args.output}")


def cmd_stats(args):
    """Display detailed statistics."""
    with Timer("Loading"):
        data = SplatIO.auto_read(args.input)

    stats = data.get_statistics()
    print(f"\n{'='*60}")
    print(f"  SplatForge - Detailed Statistics")
    print(f"{'='*60}")
    print(f"  Total Splats:     {format_number(stats['num_splats'])}")

    print(f"\n  Position Statistics:")
    print(f"    Mean:  {stats['position_mean']}")
    print(f"    Std:   {stats['position_std']}")

    print(f"\n  Scale Statistics:")
    print(f"    Mean:  {stats['scale_mean']}")
    print(f"    Min:   {stats['scale_min']}")
    print(f"    Max:   {stats['scale_max']}")

    if 'scale_distribution' in stats:
        sd = stats['scale_distribution']
        print(f"    P25:   {sd['percentile_25']:.6f}")
        print(f"    P50:   {sd['percentile_50']:.6f}")
        print(f"    P75:   {sd['percentile_75']:.6f}")
        print(f"    P95:   {sd['percentile_95']:.6f}")
        print(f"    P99:   {sd['percentile_99']:.6f}")

    print(f"\n  Opacity Statistics:")
    print(f"    Mean:  {stats['alpha_mean']:.4f}")
    print(f"    Min:   {stats['alpha_min']:.4f}")
    print(f"    Max:   {stats['alpha_max']:.4f}")

    print(f"\n  Color Statistics:")
    print(f"    Mean:  {stats['color_mean']}")

    mem = estimate_memory(stats['num_splats'])
    print(f"\n  Memory Estimate:  {format_bytes(mem['total'])}")
    print(f"{'='*60}\n")


def cmd_quality(args):
    """Analyze point cloud quality."""
    with Timer("Loading"):
        data = SplatIO.auto_read(args.input)

    quality = SplatEditor.analyze_quality(data)

    print(f"\n{'='*60}")
    print(f"  SplatForge - Quality Analysis")
    print(f"{'='*60}")
    print(f"  Quality Score:  {quality['score']}/100")

    if quality['issues']:
        print(f"\n  Issues ({len(quality['issues'])}):")
        for issue in quality['issues']:
            print(f"    [!] {issue}")

    if quality['warnings']:
        print(f"\n  Warnings ({len(quality['warnings'])}):")
        for warning in quality['warnings']:
            print(f"    [?] {warning}")

    if quality['suggestions']:
        print(f"\n  Suggestions:")
        for suggestion in quality['suggestions']:
            print(f"    -> {suggestion}")

    print(f"{'='*60}\n")


def cmd_repair(args):
    """Auto-repair point cloud and save."""
    with Timer("Loading"):
        data = SplatIO.auto_read(args.input)

    print(f"Original: {format_number(data.num_splats)} splats")

    with Timer("Repairing"):
        repaired, repairs = SplatEditor.auto_repair(data)

    for repair in repairs:
        print(f"  [Fixed] {repair}")

    print(f"Repaired: {format_number(repaired.num_splats)} splats")

    with Timer("Saving"):
        SplatIO.auto_write(repaired, args.output)

    print(f"Saved to: {args.output}")


def cmd_filter(args):
    """Filter point cloud."""
    with Timer("Loading"):
        data = SplatIO.auto_read(args.input)

    print(f"Original: {format_number(data.num_splats)} splats")

    result = data

    if args.min_alpha is not None or args.max_alpha is not None:
        min_a = args.min_alpha if args.min_alpha is not None else 0.0
        max_a = args.max_alpha if args.max_alpha is not None else 1.0
        result = SplatEditor.filter_by_alpha(result, min_a, max_a)
        print(f"After alpha filter [{min_a}, {max_a}]: {format_number(result.num_splats)} splats")

    if args.min_scale is not None or args.max_scale is not None:
        min_s = args.min_scale if args.min_scale is not None else 0.0
        max_s = args.max_scale if args.max_scale is not None else 100.0
        result = SplatEditor.filter_by_scale(result, min_s, max_s)
        print(f"After scale filter [{min_s}, {max_s}]: {format_number(result.num_splats)} splats")

    if args.subsample is not None:
        result = SplatEditor.random_subsample(result, args.subsample, seed=42)
        print(f"After subsample ({args.subsample}): {format_number(result.num_splats)} splats")

    if args.remove_outliers:
        result = SplatEditor.remove_outliers(result)
        print(f"After outlier removal: {format_number(result.num_splats)} splats")

    with Timer("Saving"):
        SplatIO.auto_write(result, args.output)

    print(f"Saved to: {args.output}")


def cmd_sample(args):
    """Generate sample point cloud."""
    shape = args.shape
    count = args.count

    with Timer("Generating"):
        data = create_sample_cloud(num_splats=count, shape=shape, seed=42)

    print(f"Generated {shape} with {format_number(data.num_splats)} splats")

    with Timer("Saving"):
        SplatIO.auto_write(data, args.output)

    print(f"Saved to: {args.output}")


def cmd_web(args):
    """Start web interface."""
    try:
        from splatforge.web.server import create_app
    except ImportError:
        print("Web interface requires Flask. Install with: pip install flask")
        sys.exit(1)

    port = args.port
    app = create_app()
    print(f"\n{'='*60}")
    print(f"  SplatForge Web Interface")
    print(f"{'='*60}")
    print(f"  URL: http://localhost:{port}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*60}\n")

    app.run(host='0.0.0.0', port=port, debug=False)


def main():
    parser = argparse.ArgumentParser(
        prog='splatforge',
        description='SplatForge - Lightweight 3D Gaussian Splat Point Cloud Intelligent Editing Engine',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  splatforge info scene.ply
  splatforge convert scene.ply scene.splat
  splatforge stats scene.ply
  splatforge quality scene.ply
  splatforge repair input.ply output.ply
  splatforge filter input.ply output.ply --min-alpha 0.1 --subsample 50000
  splatforge sample output.ply --shape sphere --count 10000
  splatforge web 8080
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # info
    p_info = subparsers.add_parser('info', help='Show point cloud information')
    p_info.add_argument('input', help='Input file path')

    # convert
    p_convert = subparsers.add_parser('convert', help='Convert between formats')
    p_convert.add_argument('input', help='Input file path')
    p_convert.add_argument('output', help='Output file path')

    # stats
    p_stats = subparsers.add_parser('stats', help='Show detailed statistics')
    p_stats.add_argument('input', help='Input file path')

    # quality
    p_quality = subparsers.add_parser('quality', help='Analyze point cloud quality')
    p_quality.add_argument('input', help='Input file path')

    # repair
    p_repair = subparsers.add_parser('repair', help='Auto-repair and save')
    p_repair.add_argument('input', help='Input file path')
    p_repair.add_argument('output', help='Output file path')

    # filter
    p_filter = subparsers.add_parser('filter', help='Filter point cloud')
    p_filter.add_argument('input', help='Input file path')
    p_filter.add_argument('output', help='Output file path')
    p_filter.add_argument('--min-alpha', type=float, help='Minimum alpha threshold')
    p_filter.add_argument('--max-alpha', type=float, help='Maximum alpha threshold')
    p_filter.add_argument('--min-scale', type=float, help='Minimum scale threshold')
    p_filter.add_argument('--max-scale', type=float, help='Maximum scale threshold')
    p_filter.add_argument('--subsample', type=int, help='Randomly subsample to N points')
    p_filter.add_argument('--remove-outliers', action='store_true', help='Remove statistical outliers')

    # sample
    p_sample = subparsers.add_parser('sample', help='Generate sample point cloud')
    p_sample.add_argument('output', help='Output file path')
    p_sample.add_argument('--shape', choices=['sphere', 'cube', 'plane', 'random'],
                          default='sphere', help='Shape type (default: sphere)')
    p_sample.add_argument('--count', type=int, default=5000, help='Number of splats (default: 5000)')

    # web
    p_web = subparsers.add_parser('web', help='Start web interface')
    p_web.add_argument('port', type=int, nargs='?', default=5000, help='Port number (default: 5000)')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Map commands to functions
    commands = {
        'info': cmd_info,
        'convert': cmd_convert,
        'stats': cmd_stats,
        'quality': cmd_quality,
        'repair': cmd_repair,
        'filter': cmd_filter,
        'sample': cmd_sample,
        'web': cmd_web,
    }

    try:
        commands[args.command](args)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
