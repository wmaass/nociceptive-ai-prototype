#!/usr/bin/env python
"""
Create ExternalLoads XML from GRF .mot file

Converts OpenSim GRF .mot file to ExternalLoads XML format required by
InverseDynamicsTool.

Usage:
    python scripts/create_external_loads_xml.py \
        --grf data/opensim_models/sample_grf.mot \
        --output data/opensim_models/sample_grf.xml
"""

import argparse
import numpy as np
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom


def load_grf_mot(grf_file: str) -> dict:
    """Load GRF data from .mot file."""
    data = {
        'time': [],
        'ground_force_r_vx': [],
        'ground_force_r_vy': [],
        'ground_force_r_vz': [],
        'ground_force_r_px': [],
        'ground_force_r_py': [],
        'ground_force_r_pz': [],
        'ground_torque_r_x': [],
        'ground_torque_r_y': [],
        'ground_torque_r_z': [],
        'ground_force_l_vx': [],
        'ground_force_l_vy': [],
        'ground_force_l_vz': [],
        'ground_force_l_px': [],
        'ground_force_l_py': [],
        'ground_force_l_pz': [],
        'ground_torque_l_x': [],
        'ground_torque_l_y': [],
        'ground_torque_l_z': [],
    }
    
    with open(grf_file, 'r') as f:
        lines = f.readlines()
    
    # Find endheader
    data_start = 0
    for i, line in enumerate(lines):
        if 'endheader' in line.lower():
            data_start = i + 1
            break
    
    # Get column headers
    headers = lines[data_start].strip().split('\t')
    
    # Parse data
    for line in lines[data_start + 1:]:
        if not line.strip():
            continue
        values = line.strip().split('\t')
        if len(values) < len(headers):
            continue
        
        row = {}
        for header, value in zip(headers, values):
            try:
                row[header.strip()] = float(value)
            except ValueError:
                continue
        
        # Extract data
        for key in data.keys():
            if key in row:
                data[key].append(row[key])
    
    # Convert to numpy arrays
    for key in data.keys():
        data[key] = np.array(data[key])
    
    return data


def create_external_loads_xml(
    grf_data: dict,
    output_path: str,
    data_file: str = None,
):
    """
    Create ExternalLoads XML file from GRF data.
    
    Args:
        grf_data: Dictionary with GRF data arrays
        output_path: Path for output XML file
        data_file: Path to GRF .mot file (for reference in XML)
    """
    # Create root element
    root = ET.Element("ExternalLoads")
    root.set("xmlns", "http://www.simtk.org/xml/1.0")
    root.set("version", "1")
    
    # Objects
    objects = ET.SubElement(root, "objects")
    
    # Right foot external force
    r_force = ET.SubElement(objects, "ExternalForce")
    r_force.set("name", "RightFoot_Force")
    
    # Applied to body
    applied_to = ET.SubElement(r_force, "applied_to_body")
    applied_to.text = "calcn_r"
    
    # Force expressed in
    force_expressed = ET.SubElement(r_force, "force_expressed_in_body")
    force_expressed.text = "ground"
    
    # Point expressed in
    point_expressed = ET.SubElement(r_force, "point_expressed_in_body")
    point_expressed.text = "ground"
    
    # Data identifiers (must match column names in .mot file)
    force_id = ET.SubElement(r_force, "force_identifier")
    force_id.text = "ground_force_r_v"
    
    point_id = ET.SubElement(r_force, "point_identifier")
    point_id.text = "ground_force_r_p"
    
    torque_id = ET.SubElement(r_force, "torque_identifier")
    torque_id.text = "ground_torque_r_"
    
    # Left foot external force
    l_force = ET.SubElement(objects, "ExternalForce")
    l_force.set("name", "LeftFoot_Force")
    
    applied_to_l = ET.SubElement(l_force, "applied_to_body")
    applied_to_l.text = "calcn_l"
    
    force_expressed_l = ET.SubElement(l_force, "force_expressed_in_body")
    force_expressed_l.text = "ground"
    
    point_expressed_l = ET.SubElement(l_force, "point_expressed_in_body")
    point_expressed_l.text = "ground"
    
    force_id_l = ET.SubElement(l_force, "force_identifier")
    force_id_l.text = "ground_force_l_v"
    
    point_id_l = ET.SubElement(l_force, "point_identifier")
    point_id_l.text = "ground_force_l_p"
    
    torque_id_l = ET.SubElement(l_force, "torque_identifier")
    torque_id_l.text = "ground_torque_l_"
    
    # Data source
    data_source = ET.SubElement(root, "datafile")
    if data_file:
        data_source.text = str(Path(data_file).absolute())
    else:
        data_source.text = "GRF_DATA_FILE"
    
    # Time range
    if len(grf_data['time']) > 0:
        time_range = ET.SubElement(root, "time_range")
        time_range.text = f"{grf_data['time'][0]:.6f} {grf_data['time'][-1]:.6f}"
    
    # Convert to pretty XML
    xml_str = ET.tostring(root, encoding='unicode')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="  ")
    
    # Write to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(pretty_xml)
    
    print(f"✓ Created ExternalLoads XML: {output_path}")
    print(f"  Time range: {grf_data['time'][0]:.3f} to {grf_data['time'][-1]:.3f} s")
    print(f"  Frames: {len(grf_data['time'])}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Create ExternalLoads XML from GRF .mot file"
    )
    parser.add_argument(
        "--grf", "-g",
        default="data/opensim_models/sample_grf.mot",
        help="Input GRF .mot file"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/opensim_models/sample_grf.xml",
        help="Output ExternalLoads XML file"
    )
    
    args = parser.parse_args()
    
    grf_file = Path(args.grf)
    if not grf_file.exists():
        print(f"✗ GRF file not found: {grf_file}")
        print("  Generating sample GRF file...")
        from scripts.generate_sample_grf import generate_grf_data
        generate_grf_data(output_path=str(grf_file))
    
    print(f"Loading GRF data from: {grf_file}")
    grf_data = load_grf_mot(str(grf_file))
    
    print(f"Creating ExternalLoads XML...")
    output_path = create_external_loads_xml(
        grf_data,
        args.output,
        data_file=str(grf_file),
    )
    
    print(f"\n✓ ExternalLoads XML created: {output_path}")
    print(f"  Use this file with InverseDynamicsTool.setExternalLoadsFileName()")


if __name__ == "__main__":
    main()

