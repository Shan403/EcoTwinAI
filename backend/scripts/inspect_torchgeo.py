"""
inspect_torchgeo.py
Programmatically inspect the installed TorchGeo version and check for OSCD100 support.
This MUST be run before any dataset loading.
"""
import sys
import importlib

def inspect_torchgeo():
    print("=" * 60)
    print("TORCHGEO INSPECTION")
    print("=" * 60)

    # Check if torchgeo is installed
    try:
        import torchgeo
        version = getattr(torchgeo, "__version__", "unknown")
        print(f"TorchGeo version: {version}")
    except ImportError:
        print("TorchGeo NOT installed.")
        return {"available": False, "version": None, "oscd100": False, "oscd_class": None, "api_info": {}}

    # List available datasets
    try:
        import torchgeo.datasets as tg_datasets
        all_attrs = dir(tg_datasets)
        print(f"\nTorchGeo datasets module attributes (first 60): {all_attrs[:60]}")
    except Exception as e:
        print(f"Could not inspect torchgeo.datasets: {e}")
        return {"available": True, "version": version, "oscd100": False, "oscd_class": None, "api_info": {}}

    # Check for OSCD100 specifically
    oscd_names = [a for a in all_attrs if "OSCD" in a.upper() or "oscd" in a.lower()]
    print(f"\nOSCD-related names found: {oscd_names}")

    oscd100_available = False
    oscd_class = None
    api_info = {}

    for name in oscd_names:
        cls = getattr(tg_datasets, name, None)
        if cls is not None:
            print(f"\nFound class: {name}")
            print(f"  Type: {cls}")
            # Inspect __init__ signature
            import inspect
            try:
                sig = inspect.signature(cls.__init__)
                params = list(sig.parameters.keys())
                print(f"  __init__ params: {params}")
                api_info[name] = {"params": params}
                # Check for 'download' and 'split' params
                has_download = "download" in params
                has_split = "split" in params
                print(f"  Has 'download' param: {has_download}")
                print(f"  Has 'split' param: {has_split}")

                # Try to get valid split values
                if hasattr(cls, "splits"):
                    print(f"  Valid splits: {cls.splits}")
                    api_info[name]["splits"] = cls.splits
                elif hasattr(cls, "_valid_splits"):
                    print(f"  Valid splits: {cls._valid_splits}")
                    api_info[name]["splits"] = cls._valid_splits
                else:
                    print("  Split values: not discoverable from class attributes")

                oscd100_available = True
                oscd_class = name
            except Exception as e:
                print(f"  Could not inspect: {e}")

    if not oscd100_available:
        print("\nOSCD100 NOT found in installed TorchGeo.")
        print("Will use custom local downloader/loader.")

    result = {
        "available": True,
        "version": version,
        "oscd100": oscd100_available,
        "oscd_class": oscd_class,
        "api_info": api_info,
    }
    print("\nInspection result:", result)
    return result

if __name__ == "__main__":
    result = inspect_torchgeo()
    import json
    import os
    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/torchgeo_inspection.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nSaved to experiments/results/torchgeo_inspection.json")
