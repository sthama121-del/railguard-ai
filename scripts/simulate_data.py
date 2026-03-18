"""
scripts/simulate_data.py
RailGuard AI — Synthetic Railroad Data Simulation Engine

Generates realistic sensor telemetry, GPS events, maintenance logs,
work orders, inspection reports, and failure events for 150 locomotives.

Usage:
    python scripts/simulate_data.py --locomotives 150 --days 365
"""

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from loguru import logger
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.etl.utils import load_config, ensure_dirs

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

# ── Constants ──────────────────────────────────────────────────────────────

LOCO_MODELS = {
    "GE ES44AC":  {"hp": 4400, "failure_profile": "traction_motor", "count": 60},
    "EMD SD70ACe": {"hp": 4300, "failure_profile": "bearing",        "count": 50},
    "GE AC4400CW": {"hp": 4400, "failure_profile": "brake",          "count": 40},
}

ROUTES = {
    "Transcon":     {"stress": 0.7, "gradient": 2.1, "distance_mi": 1800},
    "Coal_Corridor": {"stress": 0.9, "gradient": 3.5, "distance_mi": 450},
    "Grain_Belt":   {"stress": 0.4, "gradient": 0.8, "distance_mi": 900},
    "Intermodal_NW": {"stress": 0.6, "gradient": 2.8, "distance_mi": 1200},
}

COMPONENT_TYPES = [
    "traction_motor", "wheel_bearing", "brake_cylinder", "air_compressor",
    "diesel_engine", "cooling_system", "fuel_injector", "cab_HVAC",
    "horn_bell", "coupler", "truck_frame", "dynamic_brake"
]

TECHNICIAN_IDS = [f"TECH-{i:03d}" for i in range(1, 41)]
YARDS = ["Galesburg_IL", "Barstow_CA", "Alliance_NE", "Havre_MT",
         "Spokane_WA", "Kansas_City_MO", "Memphis_TN", "Denver_CO"]

# Normal sensor baseline ranges
SENSOR_BASELINES = {
    "engine_temp_c":          (82, 92),
    "oil_pressure_psi":       (52, 62),
    "vibration_g":            (0.3, 0.8),
    "brake_pressure_psi":     (100, 115),
    "fuel_flow_gph":          (18, 28),
    "coolant_temp_c":         (80, 90),
    "traction_motor_temp_c":  (85, 100),
    "axle_speed_rpm":         (600, 900),
}


def generate_locomotive_master(n_locos: int) -> pd.DataFrame:
    """Generate static locomotive master records."""
    logger.info(f"Generating {n_locos} locomotive master records...")
    records = []
    loco_id = 100

    for model, props in LOCO_MODELS.items():
        for _ in range(props["count"]):
            if len(records) >= n_locos:
                break
            build_year = random.randint(2005, 2020)
            records.append({
                "loco_id": f"L-{loco_id}",
                "model": model,
                "horsepower": props["hp"],
                "failure_profile": props["failure_profile"],
                "build_year": build_year,
                "age_years": 2024 - build_year,
                "total_miles": random.randint(50_000, 800_000),
                "home_yard": random.choice(YARDS),
                "current_status": random.choices(
                    ["active", "shop", "standby"], weights=[0.80, 0.10, 0.10]
                )[0],
                "last_overhaul_date": fake.date_between(
                    start_date="-3y", end_date="-30d"
                ).strftime("%Y-%m-%d"),
            })
            loco_id += 1

    return pd.DataFrame(records[:n_locos])


def _inject_failure_pattern(
    readings: list,
    failure_profile: str,
    failure_start_offset: int,
    total_hours: int,
) -> list:
    """Inject realistic degradation pattern leading up to a failure."""
    ramp_hours = random.randint(72, 168)  # 3–7 days of degradation before failure

    for i, reading in enumerate(readings):
        hours_to_failure = failure_start_offset - i
        if hours_to_failure < 0 or hours_to_failure > ramp_hours:
            continue

        # Linear degradation ramp: 0 at ramp start → 1 at failure
        severity = 1.0 - (hours_to_failure / ramp_hours)
        severity = max(0, severity)

        if failure_profile == "traction_motor":
            reading["traction_motor_temp_c"] += severity * random.uniform(20, 45)
            reading["engine_temp_c"] += severity * random.uniform(5, 15)
            reading["fuel_flow_gph"] += severity * random.uniform(3, 8)
        elif failure_profile == "bearing":
            reading["vibration_g"] += severity * random.uniform(1.5, 3.5)
            reading["axle_speed_rpm"] += severity * random.uniform(-100, 100)
            reading["engine_temp_c"] += severity * random.uniform(3, 10)
        elif failure_profile == "brake":
            reading["brake_pressure_psi"] -= severity * random.uniform(15, 35)
            reading["vibration_g"] += severity * random.uniform(0.5, 1.5)

    return readings


def generate_sensor_telemetry(
    loco_df: pd.DataFrame, days: int
) -> pd.DataFrame:
    """Generate hourly sensor telemetry with realistic failure patterns."""
    logger.info(f"Generating {days} days of hourly telemetry for {len(loco_df)} locos...")
    all_readings = []

    start_date = datetime(2024, 1, 1)
    total_hours = days * 24

    for _, loco in tqdm(loco_df.iterrows(), total=len(loco_df), desc="Locos"):
        loco_id = loco["loco_id"]
        failure_profile = loco["failure_profile"]
        age_factor = min(1.0, loco["age_years"] / 15)  # Older = more noise

        # Decide failure events for this loco (Poisson process)
        n_failures = np.random.poisson(2.5)
        failure_hours = sorted(
            random.sample(range(336, total_hours), min(n_failures, total_hours - 336))
        )

        # Generate baseline readings
        readings = []
        for h in range(total_hours):
            ts = start_date + timedelta(hours=h)
            reading = {"loco_id": loco_id, "timestamp": ts}

            for sensor, (lo, hi) in SENSOR_BASELINES.items():
                base = random.uniform(lo, hi)
                # Add age-based drift
                drift = age_factor * random.uniform(0, (hi - lo) * 0.15)
                # Add random noise
                noise = random.gauss(0, (hi - lo) * 0.02)
                reading[sensor] = round(max(0, base + drift + noise), 2)

            reading["route"] = random.choice(list(ROUTES.keys()))
            reading["speed_mph"] = round(random.uniform(20, 65), 1)
            reading["load_tons"] = round(random.uniform(4000, 18000), 0)
            readings.append(reading)

        # Inject failure patterns
        for fh in failure_hours:
            readings = _inject_failure_pattern(
                readings, failure_profile, fh, total_hours
            )

        # Mark failure hours
        failure_set = set(failure_hours)
        for i, reading in enumerate(readings):
            reading["is_failure_hour"] = int(i in failure_set)

        all_readings.extend(readings)

    df = pd.DataFrame(all_readings)
    logger.info(f"Generated {len(df):,} telemetry records")
    return df


def generate_failure_events(
    loco_df: pd.DataFrame, telemetry_df: pd.DataFrame
) -> pd.DataFrame:
    """Extract failure events from telemetry data."""
    logger.info("Extracting failure events...")
    failures = telemetry_df[telemetry_df["is_failure_hour"] == 1].copy()

    # Deduplicate: keep first failure hour per loco per week
    failures["week"] = failures["timestamp"].dt.isocalendar().week
    failures = (
        failures.sort_values("timestamp")
        .drop_duplicates(subset=["loco_id", "week"])
    )

    loco_info = loco_df[["loco_id", "failure_profile", "model"]].set_index("loco_id")

    records = []
    for _, row in failures.iterrows():
        profile = loco_info.loc[row["loco_id"], "failure_profile"]
        component_map = {
            "traction_motor": "traction_motor",
            "bearing": "wheel_bearing",
            "brake": "brake_cylinder",
        }
        component = component_map.get(profile, random.choice(COMPONENT_TYPES))

        records.append({
            "failure_id": f"FAIL-{len(records)+1:05d}",
            "loco_id": row["loco_id"],
            "failure_timestamp": row["timestamp"],
            "component": component,
            "severity": random.choices(["minor", "moderate", "major"], weights=[0.4, 0.4, 0.2])[0],
            "downtime_hours": round(random.uniform(4, 96), 1),
            "repair_cost_usd": round(random.uniform(2000, 85000), 0),
            "failure_mode": f"{component}_degradation",
            "detected_by": random.choice(["sensor_alert", "technician_inspection", "driver_report"]),
        })

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df):,} failure events")
    return df


def generate_maintenance_logs(
    loco_df: pd.DataFrame, failure_df: pd.DataFrame, days: int
) -> pd.DataFrame:
    """Generate maintenance log entries."""
    logger.info("Generating maintenance logs...")
    records = []
    start_date = datetime(2024, 1, 1)

    maintenance_types = [
        ("PM_A", "Preventive Maintenance Class A", 0.5),
        ("PM_B", "Preventive Maintenance Class B", 0.3),
        ("Corrective", "Corrective Maintenance", 0.15),
        ("Inspection", "Routine Inspection", 0.05),
    ]

    for _, loco in loco_df.iterrows():
        # Regular PMs every ~30 days
        current = start_date + timedelta(days=random.randint(0, 30))
        while current < start_date + timedelta(days=days):
            maint_type, maint_desc, _ = random.choices(
                maintenance_types, weights=[w for _, _, w in maintenance_types]
            )[0]

            components_checked = random.sample(COMPONENT_TYPES, k=random.randint(2, 6))

            records.append({
                "log_id": f"MLOG-{len(records)+1:06d}",
                "loco_id": loco["loco_id"],
                "date": current.strftime("%Y-%m-%d"),
                "maintenance_type": maint_type,
                "description": maint_desc,
                "technician_id": random.choice(TECHNICIAN_IDS),
                "yard": random.choice(YARDS),
                "duration_hours": round(random.uniform(2, 24), 1),
                "components_inspected": ", ".join(components_checked),
                "parts_replaced": random.choice([
                    "None", "Oil filter", "Air filter", "Brake pads",
                    "Cooling hose", "Fuel filter", "Wheel bearing seal"
                ]),
                "notes": _generate_maintenance_note(components_checked, loco["failure_profile"]),
                "odometer_miles": loco["total_miles"] + random.randint(0, 50000),
            })

            interval_days = random.randint(25, 45)
            current += timedelta(days=interval_days)

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df):,} maintenance log entries")
    return df


def _generate_maintenance_note(components: list, failure_profile: str) -> str:
    """Generate realistic free-text maintenance notes."""
    notes_library = {
        "traction_motor": [
            "TM-2 running warmer than spec. Recommend monitoring.",
            "Carbon brush wear noted on TM-1 and TM-3. Replaced brushes.",
            "Cooling fins on TM-4 showing minor carbon buildup. Cleaned.",
            "All traction motors within normal temp range during inspection.",
            "TM-2 armature showing early signs of insulation breakdown.",
        ],
        "bearing": [
            "Axle 3 bearing showing slight roughness. Tagged for watch.",
            "Vibration analysis indicates early-stage bearing wear, axle 2.",
            "All bearing temps and vibration within normal limits.",
            "Grease interval completed on all truck bearings.",
            "Axle 1 journal bearing seal replaced due to minor weeping.",
        ],
        "brake": [
            "Brake cylinder rod travel at high end of spec. Adjusted.",
            "BC-4 brake cylinder slow to release. Cleaned and lubricated.",
            "Brake pressure test passed. All cylinders within spec.",
            "Brake rigging inspected, minor wear noted on BC-2 push rod.",
            "Brake cylinder 3 showed 8 PSI below target. Repacked piston.",
        ],
    }
    generic_notes = [
        "All inspected systems within normal operating parameters.",
        "Minor wear observed on several components, all within tolerance.",
        "Unit dispatched in good mechanical condition.",
        "Crew reported no anomalies on last run.",
        "Pre-trip inspection completed, no defects found.",
    ]

    relevant = notes_library.get(failure_profile, [])
    pool = relevant + generic_notes
    return random.choice(pool)


def generate_work_orders(failure_df: pd.DataFrame) -> pd.DataFrame:
    """Generate work orders from failure events."""
    logger.info("Generating work orders...")
    records = []

    for _, failure in failure_df.iterrows():
        records.append({
            "wo_id": f"WO-{len(records)+1:05d}",
            "failure_id": failure["failure_id"],
            "loco_id": failure["loco_id"],
            "open_date": failure["failure_timestamp"].strftime("%Y-%m-%d"),
            "close_date": (
                failure["failure_timestamp"] + timedelta(hours=failure["downtime_hours"])
            ).strftime("%Y-%m-%d"),
            "component": failure["component"],
            "work_description": f"Repair/replace {failure['component']} - {failure['failure_mode']}",
            "technician_id": random.choice(TECHNICIAN_IDS),
            "parts_cost_usd": round(failure["repair_cost_usd"] * 0.4, 0),
            "labor_cost_usd": round(failure["repair_cost_usd"] * 0.6, 0),
            "total_cost_usd": failure["repair_cost_usd"],
            "status": "closed",
            "priority": random.choice(["critical", "high", "medium"]),
            "root_cause": f"Wear-induced {failure['failure_mode']}",
            "corrective_action": f"Replaced {failure['component']}, tested under load.",
            "technician_notes": _generate_work_order_note(failure["component"]),
        })

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df):,} work orders")
    return df


def _generate_work_order_note(component: str) -> str:
    """Generate realistic work order technician notes."""
    notes = {
        "traction_motor": (
            "Found heavy carbon deposits on armature and commutator. "
            "Insulation resistance test showed TM-2 below spec at 45 MOhm "
            "(spec: 100 MOhm min). Replaced TM-2 armature assembly. "
            "Post-repair load test passed. All four TMs tracking within 2%."
        ),
        "wheel_bearing": (
            "Bearing disassembly revealed spalling on inner race, axle 3. "
            "Measured radial clearance at 0.012 inch (spec: 0.004-0.008). "
            "Replaced bearing assembly and axle seal. "
            "Vibration signature normal on post-repair run."
        ),
        "brake_cylinder": (
            "BC-4 piston cup cracked, causing pressure loss under application. "
            "Replaced piston cup and O-ring kit. Brake cylinder 3 rod travel "
            "adjusted to 7.5 inch (was 9.2 inch). Full brake test at 90 PSI passed."
        ),
    }
    return notes.get(component, "Component replaced per standard procedure. Post-repair testing passed.")


def generate_inspection_reports(loco_df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Generate periodic inspection reports."""
    logger.info("Generating inspection reports...")
    records = []
    start_date = datetime(2024, 1, 1)

    for _, loco in loco_df.iterrows():
        # Weekly inspections
        for week in range(0, days // 7):
            date = start_date + timedelta(weeks=week)
            if random.random() > 0.85:  # ~15% skip (locomotive in service)
                continue

            defects = []
            if random.random() < 0.25:  # 25% chance of finding something
                defects.append(random.choice([
                    f"Minor oil seep at {random.choice(COMPONENT_TYPES)}",
                    "Cab seat cushion torn",
                    "Horn volume below spec",
                    "Headlight lamp replacement needed",
                    f"Slight roughness noted at {random.choice(COMPONENT_TYPES)}",
                ]))

            records.append({
                "report_id": f"INSP-{len(records)+1:06d}",
                "loco_id": loco["loco_id"],
                "inspection_date": date.strftime("%Y-%m-%d"),
                "inspector_id": random.choice(TECHNICIAN_IDS),
                "yard": random.choice(YARDS),
                "inspection_type": random.choice(["FRA_Class_I", "FRA_Class_II", "Pre_Trip", "Post_Trip"]),
                "overall_condition": random.choices(
                    ["satisfactory", "requires_attention", "defective"],
                    weights=[0.75, 0.20, 0.05]
                )[0],
                "defects_found": "; ".join(defects) if defects else "None",
                "defects_resolved": "Yes" if defects and random.random() > 0.3 else "Pending",
                "notes": (
                    f"Unit inspected at {random.choice(YARDS)}. "
                    f"{'All systems within FRA limits.' if not defects else 'See defects section.'}"
                ),
                "mileage_at_inspection": loco["total_miles"] + week * random.randint(2000, 6000),
            })

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df):,} inspection reports")
    return df


def generate_operator_notes(loco_df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Generate engineer/operator free-text comments."""
    logger.info("Generating operator notes...")
    records = []
    start_date = datetime(2024, 1, 1)

    note_templates = [
        "Noticed unusual vibration at speed above 45 mph near axle area.",
        "Cab getting unusually warm. A/C seems weak.",
        "Slight brake grab on initial application, cleared after second application.",
        "Fuel consumption seems high compared to sister units on this run.",
        "Traction motor smell during climb at Milepost {mp}.",
        "Unit ran great. No issues to report.",
        "Horn sounding weak. Needs inspection.",
        "Headlights flickering intermittently.",
        "Engine room temperature alarm went off briefly, then cleared.",
        "Sandite delivery seems low — poor traction on wet rail.",
    ]

    for _, loco in loco_df.iterrows():
        n_notes = random.randint(5, 20)
        for _ in range(n_notes):
            date = start_date + timedelta(days=random.randint(0, days - 1))
            template = random.choice(note_templates)
            note_text = template.format(mp=random.randint(100, 2000))

            records.append({
                "note_id": f"NOTE-{len(records)+1:06d}",
                "loco_id": loco["loco_id"],
                "date": date.strftime("%Y-%m-%d"),
                "operator_id": f"ENG-{random.randint(1, 200):04d}",
                "route": random.choice(list(ROUTES.keys())),
                "note": note_text,
                "severity_flag": random.choices(
                    ["info", "watch", "urgent"],
                    weights=[0.70, 0.25, 0.05]
                )[0],
            })

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df):,} operator notes")
    return df


def generate_gps_events(loco_df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Generate GPS / route event records."""
    logger.info("Generating GPS route events...")
    records = []
    start_date = datetime(2024, 1, 1)

    for _, loco in loco_df.iterrows():
        current = start_date
        while current < start_date + timedelta(days=days):
            route = random.choice(list(ROUTES.keys()))
            route_info = ROUTES[route]

            departure = current + timedelta(hours=random.randint(0, 23))
            duration_hours = route_info["distance_mi"] / random.uniform(35, 55)
            arrival = departure + timedelta(hours=duration_hours)

            records.append({
                "event_id": f"GPS-{len(records)+1:07d}",
                "loco_id": loco["loco_id"],
                "route": route,
                "departure_yard": random.choice(YARDS),
                "arrival_yard": random.choice(YARDS),
                "departure_time": departure.strftime("%Y-%m-%d %H:%M:%S"),
                "arrival_time": arrival.strftime("%Y-%m-%d %H:%M:%S"),
                "distance_miles": round(route_info["distance_mi"] * random.uniform(0.9, 1.1), 1),
                "max_gradient": route_info["gradient"],
                "route_stress_score": round(route_info["stress"] * random.uniform(0.85, 1.15), 3),
                "avg_speed_mph": round(random.uniform(35, 55), 1),
                "gross_tons": round(random.uniform(8000, 20000), 0),
                "weather_condition": random.choice(["clear", "rain", "snow", "extreme_heat", "fog"]),
            })

            # Next trip after rest
            rest_hours = random.randint(4, 18)
            current = arrival + timedelta(hours=rest_hours)

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df):,} GPS route events")
    return df


def main():
    parser = argparse.ArgumentParser(description="RailGuard AI Data Simulator")
    parser.add_argument("--locomotives", type=int, default=150)
    parser.add_argument("--days", type=int, default=365)
    args = parser.parse_args()

    cfg = load_config()
    output_dir = Path(cfg["paths"]["data_dir"]) / "raw"
    ensure_dirs([output_dir])

    logger.info("═" * 60)
    logger.info("RailGuard AI — Data Simulation Engine")
    logger.info(f"Locomotives: {args.locomotives} | Days: {args.days}")
    logger.info("═" * 60)

    # Generate all datasets
    loco_df = generate_locomotive_master(args.locomotives)
    loco_df.to_csv(output_dir / "locomotive_master.csv", index=False)
    logger.success(f"✅ locomotive_master.csv → {len(loco_df)} rows")

    telemetry_df = generate_sensor_telemetry(loco_df, args.days)
    telemetry_df.to_csv(output_dir / "sensor_telemetry.csv", index=False)
    logger.success(f"✅ sensor_telemetry.csv → {len(telemetry_df):,} rows")

    failure_df = generate_failure_events(loco_df, telemetry_df)
    failure_df.to_csv(output_dir / "failure_events.csv", index=False)
    logger.success(f"✅ failure_events.csv → {len(failure_df)} rows")

    maint_df = generate_maintenance_logs(loco_df, failure_df, args.days)
    maint_df.to_csv(output_dir / "maintenance_logs.csv", index=False)
    logger.success(f"✅ maintenance_logs.csv → {len(maint_df):,} rows")

    wo_df = generate_work_orders(failure_df)
    wo_df.to_csv(output_dir / "work_orders.csv", index=False)
    logger.success(f"✅ work_orders.csv → {len(wo_df)} rows")

    insp_df = generate_inspection_reports(loco_df, args.days)
    insp_df.to_csv(output_dir / "inspection_reports.csv", index=False)
    logger.success(f"✅ inspection_reports.csv → {len(insp_df):,} rows")

    op_notes_df = generate_operator_notes(loco_df, args.days)
    op_notes_df.to_csv(output_dir / "operator_notes.csv", index=False)
    logger.success(f"✅ operator_notes.csv → {len(op_notes_df):,} rows")

    gps_df = generate_gps_events(loco_df, args.days)
    gps_df.to_csv(output_dir / "gps_route_events.csv", index=False)
    logger.success(f"✅ gps_route_events.csv → {len(gps_df):,} rows")

    logger.info("═" * 60)
    logger.success("Data simulation complete! Files written to data/raw/")
    logger.info("Next step: python scripts/run_etl.py")


if __name__ == "__main__":
    main()
