# RailGuard AI — Data Dictionary

## locomotive_master
| Column | Type | Description |
|---|---|---|
| loco_id | str | Primary key (e.g. L-100) |
| model | str | GE ES44AC / EMD SD70ACe / GE AC4400CW |
| horsepower | int | Engine horsepower rating |
| failure_profile | str | traction_motor / bearing / brake |
| build_year | int | Year manufactured |
| age_years | int | 2024 - build_year |
| total_miles | int | Odometer at simulation start |
| home_yard | str | Assigned maintenance yard |
| current_status | str | active / shop / standby |
| last_overhaul_date | date | Date of last heavy maintenance |

## sensor_telemetry
| Column | Type | Description |
|---|---|---|
| loco_id | str | FK → locomotive_master |
| timestamp | datetime | Hourly reading timestamp |
| engine_temp_c | float | Engine block temperature (°C), normal 82–92 |
| oil_pressure_psi | float | Engine oil pressure (PSI), normal 52–62 |
| vibration_g | float | Truck vibration (g-force), normal 0.3–0.8 |
| brake_pressure_psi | float | Brake cylinder pressure (PSI), normal 100–115 |
| fuel_flow_gph | float | Fuel consumption (gal/hr), normal 18–28 |
| coolant_temp_c | float | Coolant temperature (°C), normal 80–90 |
| traction_motor_temp_c | float | Traction motor temperature (°C), normal 85–100 |
| axle_speed_rpm | float | Axle rotation speed (RPM), normal 600–900 |
| route | str | Current route assignment |
| speed_mph | float | Train speed (mph) |
| load_tons | float | Total train weight (tons) |
| is_failure_hour | int | 1 if this hour is a failure event |
| anomaly_flag | int | 1 if any sensor breaches threshold |

## failure_events
| Column | Type | Description |
|---|---|---|
| failure_id | str | Primary key (FAIL-XXXXX) |
| loco_id | str | FK → locomotive_master |
| failure_timestamp | datetime | When failure occurred |
| component | str | Failed component name |
| severity | str | minor / moderate / major |
| downtime_hours | float | Hours out of service |
| repair_cost_usd | float | Total repair cost |
| failure_mode | str | Specific failure type |
| detected_by | str | sensor_alert / technician / driver |

## training_dataset (ML-ready)
| Column | Type | Description |
|---|---|---|
| loco_id | str | Locomotive identifier |
| date | date | Observation date (daily granularity) |
| timestamp | datetime | Last telemetry reading of the day |
| failure_within_7d | int | **TARGET**: 1 if failure in next 7 days |
| engine_temp_c_mean_24h | float | Rolling 24h mean of engine temp |
| vibration_g_max_168h | float | Rolling 7d max vibration |
| ... (180 total features) | float | See feature engineering docs |
| days_since_maintenance | int | Days since last PM event |

## locomotive_risk_scores (inference output)
| Column | Type | Description |
|---|---|---|
| loco_id | str | Locomotive identifier |
| risk_score | float | Predicted failure probability (0–1) |
| risk_level | str | HIGH (>0.75) / MEDIUM (>0.40) / LOW |
| top_features | str | Top 3 SHAP-ranked risk drivers |
| scored_at | datetime | When inference was run |
| days_since_maintenance | int | Maintenance lag at scoring time |
