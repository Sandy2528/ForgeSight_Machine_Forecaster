from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "raw"

REQUIRED_FILES = ["PdM_telemetry.csv", "PdM_failures.csv", "PdM_maint.csv", "PdM_errors.csv", "PdM_machines.csv"]


def _read_csv(path):
    return pd.read_csv(path)


def load_azure_dataset(folder=DATA_DIR):
    folder = Path(folder)
    if not all((folder / f).exists() for f in REQUIRED_FILES):
        return None
    try:
        telemetry = _read_csv(folder / "PdM_telemetry.csv")
        failures = _read_csv(folder / "PdM_failures.csv")
        maintenance = _read_csv(folder / "PdM_maint.csv")
        errors = _read_csv(folder / "PdM_errors.csv")
        machines = _read_csv(folder / "PdM_machines.csv")
        return prepare_dataset(telemetry, failures, maintenance, errors, machines)
    except Exception as exc:
        raise ValueError(f"Unable to load the Azure benchmark CSV files: {exc}") from exc


def prepare_dataset(telemetry, failures=None, maintenance=None, errors=None, machines=None):
    telemetry = telemetry.copy()
    rename = {"machineID":"machine_id", "datetime":"datetime", "volt":"volt", "rotate":"rotate", "pressure":"pressure", "vibration":"vibration"}
    telemetry = telemetry.rename(columns=rename)
    if "machine_id" not in telemetry or "datetime" not in telemetry:
        raise ValueError("Telemetry must contain machineID and datetime columns.")
    telemetry["datetime"] = pd.to_datetime(telemetry["datetime"], errors="coerce")
    telemetry["machine_id"] = telemetry["machine_id"].astype(str)
    telemetry = telemetry.dropna(subset=["datetime"]).sort_values(["machine_id","datetime"])
    for c in ["volt","rotate","pressure","vibration"]:
        if c not in telemetry: telemetry[c] = pd.NA
    def prep_events(frame, event_col=None):
        if frame is None or frame.empty: return pd.DataFrame(columns=["machine_id","datetime"] + ([event_col] if event_col else []))
        x = frame.copy().rename(columns={"machineID":"machine_id"})
        x["machine_id"] = x["machine_id"].astype(str)
        x["datetime"] = pd.to_datetime(x["datetime"], errors="coerce")
        return x.dropna(subset=["datetime"]).sort_values("datetime")
    return {"telemetry":telemetry, "failures":prep_events(failures,"failure"), "maintenance":prep_events(maintenance,"comp"), "errors":prep_events(errors,"errorID"), "machines":machines if machines is not None else pd.DataFrame()}


def validate_live_telemetry(frame):
    x = frame.copy()
    x = x.rename(columns={"machineID":"machine_id", "timestamp":"datetime"})
    required = {"machine_id","datetime"}
    sensors = {"volt","rotate","pressure","vibration"}
    missing = required - set(x.columns)
    if missing: raise ValueError(f"Live CSV is missing columns: {', '.join(sorted(missing))}")
    if not (sensors & set(x.columns)): raise ValueError("Live CSV must include at least one of: volt, rotate, pressure, vibration")
    x["datetime"] = pd.to_datetime(x["datetime"], errors="coerce")
    x["machine_id"] = x["machine_id"].astype(str)
    x = x.dropna(subset=["datetime"])
    for c in sensors:
        if c not in x: x[c] = pd.NA
    return {"telemetry":x.sort_values(["machine_id","datetime"]), "failures":pd.DataFrame(columns=["machine_id","datetime","failure"]), "maintenance":pd.DataFrame(columns=["machine_id","datetime","comp"]), "errors":pd.DataFrame(), "machines":pd.DataFrame()}


def load_live_csv_folder(folder):
    folder = Path(folder)
    files = sorted(folder.glob("*.csv"))
    if not files: return None
    frames = []
    for f in files:
        try: frames.append(pd.read_csv(f))
        except Exception: continue
    if not frames: return None
    return pd.concat(frames, ignore_index=True)
