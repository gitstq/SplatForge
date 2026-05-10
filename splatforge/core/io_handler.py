"""
File I/O operations for 3D Gaussian Splat formats.

Supports reading and writing:
- PLY format (standard point cloud format)
- SPLAT format (compact binary format for 3DGS)
- Custom JSON format (for debugging and interoperability)
"""

import numpy as np
import struct
import json
import os
import logging
from typing import Optional, Tuple
from .structures import SplatData

logger = logging.getLogger(__name__)


class SplatIO:
    """Handler for reading and writing 3D Gaussian Splat files."""

    # SPLAT binary format: x(4) y(4) z(4) nx(4) ny(4) nz(4) dc(3) opacity(1) scale(1) pad(3) = 32 bytes per splat
    SPLAT_BYTE_SIZE = 32

    @staticmethod
    def read_ply(filepath: str) -> SplatData:
        """
        Read a PLY file containing Gaussian Splat data.

        Args:
            filepath: Path to the PLY file

        Returns:
            SplatData object with loaded point cloud data

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file format is invalid
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"PLY file not found: {filepath}")

        logger.info(f"Reading PLY file: {filepath}")

        with open(filepath, 'rb') as f:
            # Parse PLY header
            line = f.readline().decode('ascii').strip()
            if line != 'ply':
                raise ValueError("Not a valid PLY file: missing 'ply' magic number")

            format_type = 'ascii'
            num_vertices = 0
            properties = []
            header_end = False

            while not header_end:
                line = f.readline().decode('ascii').strip()
                if line.startswith('format'):
                    format_type = line.split()[1]
                elif line.startswith('element vertex'):
                    num_vertices = int(line.split()[2])
                elif line.startswith('property'):
                    prop_parts = line.split()
                    if len(prop_parts) >= 3:
                        properties.append((prop_parts[1], prop_parts[2]))
                elif line == 'end_header':
                    header_end = True

            logger.info(f"PLY format: {format_type}, vertices: {num_vertices}, properties: {len(properties)}")

            # Map property names to indices
            prop_map = {name: idx for idx, (_, name) in enumerate(properties)}

            if format_type == 'ascii':
                data = SplatIO._read_ply_ascii(f, num_vertices, properties, prop_map)
            elif format_type == 'binary_little_endian':
                data = SplatIO._read_ply_binary(f, num_vertices, properties, prop_map, '<')
            elif format_type == 'binary_big_endian':
                data = SplatIO._read_ply_binary(f, num_vertices, properties, prop_map, '>')
            else:
                raise ValueError(f"Unsupported PLY format: {format_type}")

        data.source_file = filepath
        logger.info(f"Successfully loaded {data.num_splats} splats from {filepath}")
        return data

    @staticmethod
    def _read_ply_ascii(f, num_vertices, properties, prop_map) -> SplatData:
        """Read ASCII PLY data."""
        positions = np.zeros((num_vertices, 3), dtype=np.float32)
        colors = np.zeros((num_vertices, 3), dtype=np.float32)
        scales = np.ones((num_vertices, 3), dtype=np.float32) * 0.01
        rotations = np.zeros((num_vertices, 4), dtype=np.float32)
        rotations[:, 0] = 1.0  # Identity quaternion (w=1)
        alphas = np.ones((num_vertices, 1), dtype=np.float32)

        has_x = 'x' in prop_map
        has_y = 'y' in prop_map
        has_z = 'z' in prop_map
        has_red = 'red' in prop_map
        has_green = 'green' in prop_map
        has_blue = 'blue' in prop_map
        has_opacity = 'opacity' in prop_map
        has_scale = 'scale_0' in prop_map
        has_rot = 'rot_0' in prop_map

        for i in range(num_vertices):
            values = f.readline().decode('ascii').strip().split()

            if has_x:
                positions[i, 0] = float(values[prop_map['x']])
            if has_y:
                positions[i, 1] = float(values[prop_map['y']])
            if has_z:
                positions[i, 2] = float(values[prop_map['z']])

            if has_red:
                colors[i, 0] = float(values[prop_map['red']]) / 255.0
            if has_green:
                colors[i, 1] = float(values[prop_map['green']]) / 255.0
            if has_blue:
                colors[i, 2] = float(values[prop_map['blue']]) / 255.0

            if has_opacity:
                # Sigmoid inverse: opacity = sigmoid(logit)
                logit = float(values[prop_map['opacity']])
                alphas[i, 0] = 1.0 / (1.0 + np.exp(-logit))

            if has_scale:
                for j in range(3):
                    key = f'scale_{j}'
                    if key in prop_map:
                        log_scale = float(values[prop_map[key]])
                        scales[i, j] = np.exp(log_scale)

            if has_rot:
                for j in range(4):
                    key = f'rot_{j}'
                    if key in prop_map:
                        rotations[i, j] = float(values[prop_map[key]])

        return SplatData(
            positions=positions,
            scales=scales,
            rotations=rotations,
            colors=colors,
            alphas=alphas,
        )

    @staticmethod
    def _read_ply_binary(f, num_vertices, properties, prop_map, endian: str) -> SplatData:
        """Read binary PLY data."""
        positions = np.zeros((num_vertices, 3), dtype=np.float32)
        colors = np.zeros((num_vertices, 3), dtype=np.float32)
        scales = np.ones((num_vertices, 3), dtype=np.float32) * 0.01
        rotations = np.zeros((num_vertices, 4), dtype=np.float32)
        rotations[:, 0] = 1.0
        alphas = np.ones((num_vertices, 1), dtype=np.float32)

        # Build format string for struct unpacking
        type_map = {
            'float': ('f', 4),
            'double': ('d', 8),
            'uchar': ('B', 1),
            'int': ('i', 4),
            'uint': ('I', 4),
            'short': ('h', 2),
            'ushort': ('H', 2),
        }

        fmt_chars = []
        prop_offsets = []
        offset = 0
        for dtype, name in properties:
            if dtype in type_map:
                char, size = type_map[dtype]
                fmt_chars.append(char)
                prop_offsets.append((name, offset, dtype))
                offset += size

        record_fmt = endian + ''.join(fmt_chars)
        record_size = struct.calcsize(record_fmt)

        for i in range(num_vertices):
            record = f.read(record_size)
            values = struct.unpack(record_fmt, record)

            for fmt_idx, (name, _, dtype) in enumerate(prop_offsets):
                val = values[fmt_idx]

                if name == 'x':
                    positions[i, 0] = val
                elif name == 'y':
                    positions[i, 1] = val
                elif name == 'z':
                    positions[i, 2] = val
                elif name == 'red':
                    colors[i, 0] = val / 255.0 if dtype == 'uchar' else val
                elif name == 'green':
                    colors[i, 1] = val / 255.0 if dtype == 'uchar' else val
                elif name == 'blue':
                    colors[i, 2] = val / 255.0 if dtype == 'uchar' else val
                elif name == 'opacity':
                    alphas[i, 0] = 1.0 / (1.0 + np.exp(-val))
                elif name.startswith('scale_'):
                    j = int(name.split('_')[1])
                    scales[i, j] = np.exp(val)
                elif name.startswith('rot_'):
                    j = int(name.split('_')[1])
                    rotations[i, j] = val

        return SplatData(
            positions=positions,
            scales=scales,
            rotations=rotations,
            colors=colors,
            alphas=alphas,
        )

    @staticmethod
    def write_ply(data: SplatData, filepath: str, binary: bool = True) -> None:
        """
        Write SplatData to a PLY file.

        Args:
            data: SplatData to write
            filepath: Output file path
            binary: If True, write in binary format; otherwise ASCII
        """
        logger.info(f"Writing PLY file: {filepath} (binary={binary})")

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

        if binary:
            SplatIO._write_ply_binary(data, filepath)
        else:
            SplatIO._write_ply_ascii(data, filepath)

        logger.info(f"Successfully wrote {data.num_splats} splats to {filepath}")

    @staticmethod
    def _write_ply_ascii(data: SplatData, filepath: str) -> None:
        """Write ASCII PLY file."""
        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {data.num_splats}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property float nx\n")
            f.write("property float ny\n")
            f.write("property float nz\n")
            f.write("property float f_dc_0\n")
            f.write("property float f_dc_1\n")
            f.write("property float f_dc_2\n")
            f.write("property float opacity\n")
            f.write("property float scale_0\n")
            f.write("property float scale_1\n")
            f.write("property float scale_2\n")
            f.write("property float rot_0\n")
            f.write("property float rot_1\n")
            f.write("property float rot_2\n")
            f.write("property float rot_3\n")
            f.write("end_header\n")

            for i in range(data.num_splats):
                x, y, z = data.positions[i]
                r, g, b = data.colors[i]
                opacity = data.alphas[i, 0]
                sx, sy, sz = data.scales[i]
                qw, qx, qy, qz = data.rotations[i]

                # Sigmoid for opacity
                logit = np.log(opacity / (1 - opacity + 1e-10))
                # Log for scales
                log_sx = np.log(max(sx, 1e-10))
                log_sy = np.log(max(sy, 1e-10))
                log_sz = np.log(max(sz, 1e-10))

                f.write(f"{x} {y} {z} 0 0 0 {r} {g} {b} {logit} "
                        f"{log_sx} {log_sy} {log_sz} {qw} {qx} {qy} {qz}\n")

    @staticmethod
    def _write_ply_binary(data: SplatData, filepath: str) -> None:
        """Write binary little-endian PLY file."""
        with open(filepath, 'wb') as f:
            header = (
                "ply\n"
                "format binary_little_endian 1.0\n"
                f"element vertex {data.num_splats}\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "property float nx\n"
                "property float ny\n"
                "property float nz\n"
                "property float f_dc_0\n"
                "property float f_dc_1\n"
                "property float f_dc_2\n"
                "property float opacity\n"
                "property float scale_0\n"
                "property float scale_1\n"
                "property float scale_2\n"
                "property float rot_0\n"
                "property float rot_1\n"
                "property float rot_2\n"
                "property float rot_3\n"
                "end_header\n"
            )
            f.write(header.encode('ascii'))

            for i in range(data.num_splats):
                x, y, z = data.positions[i]
                r, g, b = data.colors[i]
                opacity = data.alphas[i, 0]
                sx, sy, sz = data.scales[i]
                qw, qx, qy, qz = data.rotations[i]

                logit = np.log(opacity / (1 - opacity + 1e-10))
                log_sx = np.log(max(sx, 1e-10))
                log_sy = np.log(max(sy, 1e-10))
                log_sz = np.log(max(sz, 1e-10))

                # Pack: x y z nx ny nz r g b opacity s0 s1 s2 r0 r1 r2 r3
                record = struct.pack('<17f',
                    x, y, z, 0.0, 0.0, 0.0,
                    r, g, b, logit,
                    log_sx, log_sy, log_sz,
                    qw, qx, qy, qz
                )
                f.write(record)

    @staticmethod
    def read_splat(filepath: str) -> SplatData:
        """
        Read a .splat binary file.

        SPLAT format: Each splat is 31 bytes
        - position: 3x float32 (x, y, z) = 12 bytes
        - normal: 3x float32 (packed) = 12 bytes
        - color: 3x uint8 (r, g, b) = 3 bytes
        - opacity: 1x uint8 = 1 byte
        - scale: 1x uint8 = 1 byte
        - (2 bytes padding/reserved)

        Args:
            filepath: Path to the .splat file

        Returns:
            SplatData object
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"SPLAT file not found: {filepath}")

        logger.info(f"Reading SPLAT file: {filepath}")

        file_size = os.path.getsize(filepath)
        num_splats = file_size // SplatIO.SPLAT_BYTE_SIZE

        if file_size % SplatIO.SPLAT_BYTE_SIZE != 0:
            logger.warning(f"File size {file_size} is not a multiple of {SplatIO.SPLAT_BYTE_SIZE}. "
                          f"Reading {num_splats} complete splats.")

        positions = np.zeros((num_splats, 3), dtype=np.float32)
        scales = np.ones((num_splats, 3), dtype=np.float32) * 0.01
        rotations = np.zeros((num_splats, 4), dtype=np.float32)
        rotations[:, 0] = 1.0
        colors = np.zeros((num_splats, 3), dtype=np.float32)
        alphas = np.ones((num_splats, 1), dtype=np.float32)

        with open(filepath, 'rb') as f:
            for i in range(num_splats):
                record = f.read(SplatIO.SPLAT_BYTE_SIZE)
                if len(record) < SplatIO.SPLAT_BYTE_SIZE:
                    break

                values = struct.unpack('<3f3f3BBBxxx', record)
                positions[i] = values[0:3]
                # values[3:6] are normals (packed)
                colors[i, 0] = values[6] / 255.0
                colors[i, 1] = values[7] / 255.0
                colors[i, 2] = values[8] / 255.0
                alphas[i, 0] = values[9] / 255.0
                # values[10] is scale byte

        data = SplatData(
            positions=positions,
            scales=scales,
            rotations=rotations,
            colors=colors,
            alphas=alphas,
        )
        data.source_file = filepath
        logger.info(f"Successfully loaded {data.num_splats} splats from {filepath}")
        return data

    @staticmethod
    def write_splat(data: SplatData, filepath: str) -> None:
        """
        Write SplatData to a .splat binary file.

        Args:
            data: SplatData to write
            filepath: Output file path
        """
        logger.info(f"Writing SPLAT file: {filepath}")

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

        with open(filepath, 'wb') as f:
            for i in range(data.num_splats):
                x, y, z = data.positions[i]
                r = int(np.clip(data.colors[i, 0] * 255, 0, 255))
                g = int(np.clip(data.colors[i, 1] * 255, 0, 255))
                b = int(np.clip(data.colors[i, 2] * 255, 0, 255))
                opacity = int(np.clip(data.alphas[i, 0] * 255, 0, 255))
                scale = int(np.clip(data.scales[i].mean() * 100, 0, 255))

                record = struct.pack('<3f3f3BBBxxx',
                    x, y, z,
                    0.0, 0.0, 0.0,  # normals
                    r, g, b, opacity, scale
                )
                f.write(record)

        logger.info(f"Successfully wrote {data.num_splats} splats to {filepath}")

    @staticmethod
    def read_json(filepath: str) -> SplatData:
        """
        Read a JSON file containing SplatData.

        Args:
            filepath: Path to the JSON file

        Returns:
            SplatData object
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"JSON file not found: {filepath}")

        logger.info(f"Reading JSON file: {filepath}")

        with open(filepath, 'r') as f:
            obj = json.load(f)

        data = SplatData(
            positions=np.array(obj.get('positions', []), dtype=np.float32),
            scales=np.array(obj.get('scales', []), dtype=np.float32),
            rotations=np.array(obj.get('rotations', []), dtype=np.float32),
            colors=np.array(obj.get('colors', []), dtype=np.float32),
            alphas=np.array(obj.get('alphas', []), dtype=np.float32).reshape(-1, 1),
            source_file=obj.get('source_file', filepath),
            description=obj.get('description', ''),
        )

        logger.info(f"Successfully loaded {data.num_splats} splats from {filepath}")
        return data

    @staticmethod
    def write_json(data: SplatData, filepath: str, indent: int = 2) -> None:
        """
        Write SplatData to a JSON file.

        Args:
            data: SplatData to write
            filepath: Output file path
            indent: JSON indentation level
        """
        logger.info(f"Writing JSON file: {filepath}")

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

        obj = {
            "description": data.description,
            "source_file": data.source_file,
            "num_splats": data.num_splats,
            "positions": data.positions.tolist(),
            "scales": data.scales.tolist(),
            "rotations": data.rotations.tolist(),
            "colors": data.colors.tolist(),
            "alphas": data.alphas.tolist(),
        }

        with open(filepath, 'w') as f:
            json.dump(obj, f, indent=indent)

        logger.info(f"Successfully wrote {data.num_splats} splats to {filepath}")

    @staticmethod
    def auto_read(filepath: str) -> SplatData:
        """
        Automatically detect file format and read.

        Args:
            filepath: Path to the point cloud file

        Returns:
            SplatData object
        """
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.ply':
            return SplatIO.read_ply(filepath)
        elif ext == '.splat':
            return SplatIO.read_splat(filepath)
        elif ext == '.json':
            return SplatIO.read_json(filepath)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Supported: .ply, .splat, .json")

    @staticmethod
    def auto_write(data: SplatData, filepath: str, **kwargs) -> None:
        """
        Automatically detect format from extension and write.

        Args:
            data: SplatData to write
            filepath: Output file path
        """
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.ply':
            SplatIO.write_ply(data, filepath, **kwargs)
        elif ext == '.splat':
            SplatIO.write_splat(data, filepath)
        elif ext == '.json':
            SplatIO.write_json(data, filepath, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Supported: .ply, .splat, .json")
