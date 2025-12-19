#!/usr/bin/env python
"""
Convert GRF .mot file to OpenSim ExternalLoads XML format

OpenSim's InverseDynamicsTool typically requires ExternalLoads XML format
for ground reaction forces, not just .mot files.

Usage:
    python scripts/grf_to_external_loads.py --input data/opensim_models/sample_grf.mot --output data/opensim_models/sample_grf.xml
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np


def mot_to_external_loads(mot_file: str, output_file: str):
    """
    Convert GRF .mot file to OpenSim ExternalLoads XML format.
    
    Args:
        mot_file: Path to input .mot file
        output_file: Path to output .xml file
    """
    mot_path = Path(mot_file)
    output_path = Path(output_file)
    
    # Read .mot file
    with open(mot_path, 'r') as f:
        lines = f.readlines()
    
    # Find data start
    data_start = 0
    headers = []
    for i, line in enumerate(lines):
        if 'endheader' in line.lower():
            data_start = i + 1
            # Get headers from next line
            if i + 1 < len(lines):
                headers = lines[i + 1].strip().split('\t')
            break
    
    # Create ExternalLoads XML structure
    root = ET.Element("ExternalLoads")
    root.set("version", "1")
    
    # Add objects element
    objects = ET.SubElement(root, "objects")
    
    # Create ExternalForce for right foot
    right_force = ET.SubElement(objects, "ExternalForce")
    right_force.set("name", "RightFoot_GRF")
    right_force.set("applied_to_body", "calcn_r")
    right_force.set("force_expressed_in_body", "ground")
    right_force.set("point_expressed_in_body", "ground")
    
    # Data source
    data_source = ET.SubElement(right_force, "data_source")
    file_name = ET.SubElement(data_source, "file_name")
    file_name.text = str(mot_path.absolute())
    
    # Force columns
    force_columns = ET.SubElement(data_source, "force_columns")
    force_columns.text = "ground_force_r_vx ground_force_r_vy ground_force_r_vz"
    
    # Point columns
    point_columns = ET.SubElement(data_source, "point_columns")
    point_columns.text = "ground_force_r_px ground_force_r_py ground_force_r_pz"
    
    # Torque columns
    torque_columns = ET.SubElement(data_source, "torque_columns")
    torque_columns.text = "ground_torque_r_x ground_torque_r_y ground_torque_r_z"
    
    # Create ExternalForce for left foot
    left_force = ET.SubElement(objects, "ExternalForce")
    left_force.set("name", "LeftFoot_GRF")
    left_force.set("applied_to_body", "calcn_l")
    left_force.set("force_expressed_in_body", "ground")
    left_force.set("point_expressed_in_body", "ground")
    
    # Data source
    data_source = ET.SubElement(left_force, "data_source")
    file_name = ET.SubElement(data_source, "file_name")
    file_name.text = str(mot_path.absolute())
    
    # Force columns
    force_columns = ET.SubElement(data_source, "force_columns")
    force_columns.text = "ground_force_l_vx ground_force_l_vy ground_force_l_vz"
    
    # Point columns
    point_columns = ET.SubElement(data_source, "point_columns")
    point_columns.text = "ground_force_l_px ground_force_l_py ground_force_l_pz"
    
    # Torque columns
    torque_columns = ET.SubElement(data_source, "torque_columns")
    torque_columns.text = "ground_torque_l_x ground_torque_l_y ground_torque_l_z"
    
    # Write XML
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    
    print(f"✓ Created ExternalLoads XML: {output_path}")
    print(f"  References GRF file: {mot_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Convert GRF .mot to ExternalLoads XML")
    parser.add_argument("--input", "-i", required=True,
                       help="Input .mot file")
    parser.add_argument("--output", "-o", required=True,
                       help="Output .xml file")
    
    args = parser.parse_args()
    
    mot_to_external_loads(args.input, args.output)


if __name__ == "__main__":
    main()

