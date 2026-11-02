import pandas as pd

from pathlib import Path

from .preprocessing import extract_q_paper_style

def load_metadata(filepath=None):
    """Load battery metadata from CSV file."""
    if filepath is None:
        # Automatically locate metadata.csv in data/ relative to project root
        project_root = Path(__file__).parent.parent.parent
        filepath = project_root / "data" / "metadata.csv"
    return pd.read_csv(filepath)

def get_discharge_cycles(metadata_df):
    """
    Extract discharge cycles from metadata and compute SOH.
    
    Returns:
        DataFrame with discharge cycles and SOH values
    """
    # Filter discharge cycles
    discharge_df = metadata_df[metadata_df['type'] == 'discharge'].copy()

    # Ensure chronological order within each battery
    discharge_df = discharge_df.sort_values(['battery_id', 'test_id'])

    # Convert Capacity to numeric
    discharge_df['Capacity'] = pd.to_numeric(discharge_df['Capacity'], errors='coerce')
    
    # Drop invalid rows (no capacity data)
    discharge_df = discharge_df.dropna(subset=['Capacity'])
    
    # Assign cycle number per battery
    discharge_df['cycle_number'] = discharge_df.groupby('battery_id').cumcount() + 1
    
    return discharge_df

def get_charge_cycles(metadata_df, Q0_lookup, V_MIN=3.5, V_MAX=4.2, delta_V=0.01):
    """Extract charge cycles and paper-style q curves.

    Returns:
        DataFrame with charge cycles and normalized q curves
    """

    # Filter charge cycles
    charge_rows = metadata_df[metadata_df['type'] == 'charge'].copy()

    # Ensure chronological order within each battery
    charge_rows = charge_rows.sort_values(['battery_id', 'test_id'])

    # Assign cycle number per battery (1-indexed)
    charge_rows['cycle_number'] = charge_rows.groupby('battery_id').cumcount() + 1

    charge_data = []

    for _, row in charge_rows.iterrows():
        project_root = Path(__file__).parent.parent.parent
        filepath = project_root / "data" / "raw" / row['filename']
        bid = row['battery_id']

        # Skip if no initial capacity available
        if bid not in Q0_lookup:
            continue

        thresholds, q_norm = extract_q_paper_style(
            fpath=filepath,
            Q0=Q0_lookup[bid],
            V_MIN=V_MIN,
            V_MAX=V_MAX,
            delta_V=delta_V
        )

        if q_norm is None:
            continue

        charge_data.append({
            'battery_id': bid,
            "test_id": row["test_id"],
            'cycle_number': row['cycle_number'],
            'thresholds': thresholds,
            'curve': q_norm
        })

    return pd.DataFrame(charge_data)
